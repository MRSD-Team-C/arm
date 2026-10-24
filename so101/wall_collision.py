"""Wall-aware path planning for the SO-101: keep every link on the robot's side
of a planar wall while the tip moves to a point on that wall.

Model:
  - The wall is an infinite plane (n, p0) in the robot base frame, with n
    pointing from the wall toward the robot (the free side). Signed distance of
    a point p is n . (p - p0): positive = free side, negative = inside the wall.
  - The arm is approximated by points sampled along the straight segments
    between consecutive joint origins, plus the tip (Chain.fk frames). Points
    farther than tip_zone (along the chain) from the tip must keep `clearance`
    from the wall; points within tip_zone (the gripper end, which has to get
    close to reach the target) only need the smaller `tip_clearance`.

Planning (plan_to_target / plan_to_joints): build candidate paths
  direct:          q_start -> q_goal
  retreat(-direct): q_start -> pull tip back along n -> [in front of the goal ->] q_goal
  home(-direct):    q_start -> q_home -> [in front of the goal ->] q_goal
for several IK solutions of the goal (the arm has 5 DOF for a 3-DOF position,
so the same tip position is reachable with the elbow/wrist folded differently),
collision-check each one densely in joint space, and return the cheapest
feasible one (direct paths are all checked before any detour is built). Paths are straight lines in joint space with all joints
interpolated together -- the caller must execute them waypoint by waypoint,
not by sending only the final pose (per-joint rate limiting would bend the
motion off the checked path).

    python -m so101.wall_collision     # self-test with a synthetic (moving) wall
"""

import sys

import numpy as np

from so101.ik import Chain, ik, ik_approach

DEFAULT_CLEARANCE = 0.03    # m, arm body <-> wall (covers link thickness + calibration error)
DEFAULT_TIP_ZONE = 0.05     # m along the chain from the tip: gripper end, only needs tip_clearance
DEFAULT_TIP_CLEARANCE = 0.005  # m, gripper end <-> wall; keep it below the goal's standoff
DEFAULT_RETREAT = 0.06      # m, back-off distance along the wall normal for detour paths
DEFAULT_CHECK_STEP = np.radians(1.0)  # max joint change between collision-checked samples
POINT_SPACING = 0.02        # m, sample spacing along each link segment


# ------------------------------------------------------------------- wall


class Wall:
    """Plane n . (p - p0) = 0 in the robot base frame, n toward the free side."""

    def __init__(self, normal, point):
        n = np.asarray(normal, dtype=float)
        self.n = n / np.linalg.norm(n)
        self.p0 = np.asarray(point, dtype=float)
        # The robot base (origin) must be on the free side.
        if self.distance(np.zeros(3)) < 0:
            self.n = -self.n

    def distance(self, p):
        """Signed distance(s) of point(s) p (..., 3) to the wall."""
        return (np.asarray(p) - self.p0) @ self.n

    def project(self, p):
        """Closest point on the wall to p."""
        return np.asarray(p) - self.distance(p) * self.n

    def __repr__(self):
        return f"Wall(n={self.n.round(3)}, p0={self.p0.round(3)})"


def _fit_plane(pts, rng, iters, inlier_m, anchor=None):
    """RANSAC plane fit, refined by least squares on the inliers.

    With anchor, every hypothesis passes through it (2 random points + anchor);
    otherwise hypotheses are 3 random points. All hypotheses are scored in one
    matrix product. Returns (normal, centroid, n_inliers) or None.
    """
    if len(pts) < 3:
        return None
    idx = rng.integers(0, len(pts), size=(iters, 3))
    a = pts[idx[:, 0]] if anchor is None else np.broadcast_to(anchor, (iters, 3))
    n = np.cross(pts[idx[:, 1]] - a, pts[idx[:, 2]] - a)
    norm = np.linalg.norm(n, axis=1)
    ok = norm > 1e-9
    if not ok.any():
        return None
    n, a = n[ok] / norm[ok, None], a[ok]
    counts = np.count_nonzero(np.abs(pts @ n.T - np.sum(n * a, axis=1)) < inlier_m, axis=0)
    best = int(np.argmax(counts))
    inliers = pts[np.abs((pts - a[best]) @ n[best]) < inlier_m]
    centroid = inliers.mean(axis=0)
    normal = np.linalg.svd(inliers - centroid, full_matrices=False)[2][-1]
    return normal, centroid, len(inliers)


def _angle_deg(n1, n2):
    return float(np.degrees(np.arccos(np.clip(abs(n1 @ n2), -1.0, 1.0))))


class WallTracker:
    """Re-fit the wall plane every frame, so the planner follows a wall that moves.

    Acquire: the first fit (or after the wall was lost) needs the detected target,
    which is on the wall -- every RANSAC hypothesis passes through it, so other
    big planes in view (floor, table) can't win. It is rejected if its normal is
    tilted more than max_tilt_deg from the camera's optical axis.

    Track: afterwards only points within `band` of the current plane are used
    (no target needed, so the wall is still followed while the circle is hidden),
    and a fit that turns more than max_turn_deg from the current plane is
    rejected. The band is centred on the latest estimate, so it limits how far
    the wall may move between two frames, not in total. If tracking fails (the
    wall jumped out of the band) and the target is visible, the wall is
    re-acquired through it in the same frame. Either way the arm's own points
    (FK skeleton, calibrated into the camera view) are removed first, so a
    gripper touching the wall can't pull the fit toward it.

    `wall` only changes when the fit differs from it by more than update_m /
    update_deg (depth noise would otherwise change it every frame), so
    `tracker.wall is not old_wall` means "moved enough to re-check the path".
    `misses` > 0 means this frame's fit failed and `wall` is stale; after
    lost_after consecutive misses it gives up (wall = None) and waits for the
    target to acquire again.
    """

    def __init__(self, R, t, band=0.05, inlier_m=0.01, min_inliers=150, max_tilt_deg=60.0,
                 max_turn_deg=15.0, update_m=0.002, update_deg=0.5, lost_after=3,
                 arm_margin=0.04, seed=0):
        self.R, self.t = np.asarray(R, dtype=float), np.asarray(t, dtype=float)
        self.band, self.inlier_m, self.min_inliers = band, inlier_m, min_inliers
        self.max_tilt_deg, self.max_turn_deg = max_tilt_deg, max_turn_deg
        self.update_m, self.update_deg = update_m, update_deg
        self.lost_after, self.arm_margin = lost_after, arm_margin
        self.rng = np.random.default_rng(seed)
        self.wall = None
        self.misses = 0  # consecutive failed fits

    def reset(self):
        self.wall, self.misses = None, 0

    def update(self, points_cam, anchor_cam=None, arm_points=None):
        """One frame: camera-frame cloud, optional target (camera frame), optional arm
        points (robot frame). Returns the current Wall (possibly unchanged) or None."""
        pts = np.asarray(points_cam, dtype=float) @ self.R.T + self.t
        if arm_points is not None and len(pts):
            # Only points inside the arm's bounding box can be near it.
            near = np.all((pts > arm_points.min(axis=0) - self.arm_margin)
                          & (pts < arm_points.max(axis=0) + self.arm_margin), axis=1)
            cand = pts[near]
            d2 = ((cand[:, None, :] - arm_points[None, :, :]) ** 2).sum(-1).min(axis=1)
            near[near] = d2 <= self.arm_margin ** 2
            pts = pts[~near]

        fit = None
        if self.wall is not None:
            band = pts[np.abs(self.wall.distance(pts)) < self.band]
            if len(band) >= self.min_inliers:
                fit = _fit_plane(band, self.rng, 60, self.inlier_m)
                if fit and (fit[2] < self.min_inliers
                            or _angle_deg(fit[0], self.wall.n) > self.max_turn_deg):
                    fit = None
        if fit is None and anchor_cam is not None and len(pts) >= self.min_inliers:
            anchor = self.R @ np.asarray(anchor_cam, dtype=float) + self.t
            fit = _fit_plane(pts, self.rng, 300, self.inlier_m, anchor=anchor)
            if fit and _angle_deg(fit[0], self.R[:, 2]) > self.max_tilt_deg:
                fit = None
        if fit is None or fit[2] < self.min_inliers:
            self.misses += 1
            if self.wall is not None and self.misses >= self.lost_after:
                self.wall = None
            return self.wall

        self.misses = 0
        new = Wall(fit[0], fit[1])
        old = self.wall
        if (old is None or abs(new.distance(old.p0)) > self.update_m
                or _angle_deg(new.n, old.n) > self.update_deg):
            self.wall = new
        return self.wall


def depth_to_points(depth_m, intr, stride=8, max_depth=2.0):
    """Deproject every stride-th pixel of a depth image (color-aligned) to camera-frame
    points, pinhole model (the D435 color stream has no distortion)."""
    d = depth_m[::stride, ::stride]
    v, u = np.mgrid[0:depth_m.shape[0]:stride, 0:depth_m.shape[1]:stride]
    ok = (d > 0) & (d < max_depth)
    z = d[ok]
    x = (u[ok] - intr.ppx) / intr.fx * z
    y = (v[ok] - intr.ppy) / intr.fy * z
    return np.stack([x, y, z], axis=1)


# ----------------------------------------------------------- arm geometry


def arm_skeleton(chain, q):
    """Points every POINT_SPACING along the segments between consecutive joint
    origins and the tip (robot frame), and each point's arc length to the tip."""
    T, _, origins = chain.fk(q, frames=True)
    nodes = np.vstack([origins, T[:3, 3]])
    seg = np.diff(nodes, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    # Arc length from each node to the tip, walking back along the chain.
    to_tip = np.concatenate([np.cumsum(seg_len[::-1])[::-1], [0.0]])

    pts, arc = [nodes[-1:]], [np.zeros(1)]
    for i in range(len(seg)):
        k = max(1, int(np.ceil(seg_len[i] / POINT_SPACING)))
        s = np.arange(k) / k
        pts.append(nodes[i] + s[:, None] * seg[i])
        arc.append(to_tip[i] - s * seg_len[i])
    return np.vstack(pts), np.concatenate(arc)


class ArmCollisionModel:
    """Wall clearance check for the arm, points sampled along the joint-origin skeleton."""

    def __init__(self, chain, wall, clearance=DEFAULT_CLEARANCE, tip_zone=DEFAULT_TIP_ZONE,
                 tip_clearance=DEFAULT_TIP_CLEARANCE):
        self.chain = chain
        self.wall = wall
        self.clearance = clearance
        self.tip_zone = tip_zone
        self.tip_clearance = tip_clearance

    def points(self, q):
        """(points (N, 3), required wall distance per point (N,))."""
        pts, arc = arm_skeleton(self.chain, q)
        required = np.where(arc < self.tip_zone, self.tip_clearance, self.clearance)
        return pts, required

    def violation(self, q):
        """Worst (required - actual) wall distance over the arm, in m. <= 0 means clear."""
        pts, required = self.points(q)
        return float(np.max(required - self.wall.distance(pts)))

    def check_path(self, waypoints, step=DEFAULT_CHECK_STEP):
        """True if the joint-space polyline through waypoints stays clear of the wall.

        If the start pose already violates the model (e.g. the wall was just
        estimated with the arm near it), the path may still be accepted as long
        as it never gets worse than it was and, once clear, stays clear -- so the
        planner can always back the arm out.
        """
        allowed = max(0.0, self.violation(waypoints[0]))
        for q in densify(waypoints, step)[1:]:
            v = self.violation(q)
            if v > allowed + 1e-4:
                return False
            allowed = max(0.0, min(allowed, v))
        return True


# ---------------------------------------------------------------- planning


def densify(waypoints, step=DEFAULT_CHECK_STEP):
    """Linear joint-space interpolation through waypoints, max joint change <= step
    between consecutive samples (all joints moving together). Includes both ends."""
    out = [np.asarray(waypoints[0], dtype=float)]
    for a, b in zip(waypoints[:-1], waypoints[1:]):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        n = max(1, int(np.ceil(np.max(np.abs(b - a)) / step)))
        out.extend(a + (b - a) * (i / n) for i in range(1, n + 1))
    return out


def path_length(waypoints):
    return float(sum(np.max(np.abs(np.asarray(b) - np.asarray(a)))
                     for a, b in zip(waypoints[:-1], waypoints[1:])))


def _goal_solutions(chain, target, seeds, n_random, rng, approach=None):
    """Distinct converged IK solutions for target, trying the given seeds first.

    Returns [(q, angle_rad)]: with an approach direction the tool axis is also
    turned toward it (ik_approach) and angle is what is left; otherwise 0.
    """
    sols = []
    starts = list(seeds) + [rng.uniform(chain.lower, chain.upper) for _ in range(n_random)]
    for s in starts:
        if approach is None:
            q, ok, _ = ik(chain, target, q0=s, restarts=1)
            angle = 0.0
        else:
            q, ok, _, angle = ik_approach(chain, target, approach, q0=s, restarts=1)
        if ok and all(np.max(np.abs(q - p)) > np.radians(5) for p, _ in sols):
            sols.append((q, angle))
    return sols


def tool_angle(chain, q, approach):
    """Angle (rad) between the tool approach axis (tip +Z) at q and `approach`."""
    z = chain.fk(q)[:3, 2]
    a = np.asarray(approach, dtype=float)
    return float(np.arccos(np.clip(z @ a / np.linalg.norm(a), -1.0, 1.0)))


def _detour_paths(chain, model, q_start, q_back, q_goal, goal_pos, q_home, retreat):
    """Candidate paths from q_start to q_goal that avoid the wall by backing away from it
    first (q_back: IK of the current tip pulled back by retreat, or None)."""
    q_front, ok_front, _ = ik(chain, goal_pos + retreat * model.wall.n, q0=q_goal, restarts=1)
    paths = []
    if q_back is not None:
        paths.append(("retreat-direct", [q_start, q_back, q_goal]))
    if ok_front:
        if q_back is not None:
            paths.append(("retreat", [q_start, q_back, q_front, q_goal]))
        if q_home is not None:
            paths.append(("home", [q_start, q_home, q_front, q_goal]))
    if q_home is not None:
        paths.append(("home-direct", [q_start, q_home, q_goal]))
    return paths


def _first_safe(model, candidates):
    """Cheapest collision-free (kind, waypoints, q_goal) of candidates, or None."""
    for kind, wps, g in sorted(candidates, key=lambda c: path_length(c[1])):
        if model.check_path(wps):
            return dict(waypoints=wps, kind=kind, q_goal=g)
    return None


def _retreat_pose(chain, model, q_start, retreat):
    tip = chain.fk(q_start)[:3, 3]
    q_back, ok, _ = ik(chain, tip + retreat * model.wall.n, q0=q_start, restarts=1)
    return q_back if ok else None


def plan_to_target(chain, model, q_start, target, q_home=None, q_prev_goal=None,
                   retreat=DEFAULT_RETREAT, n_random=6, rng=None, approach=None,
                   max_angle_deg=None, angle_slack_deg=2.0):
    """Plan a wall-safe joint path that puts the tip at target.

    Tries IK solutions seeded from the current pose, the previous goal and home
    first (cheap, and they keep the arm configuration consistent between
    replans); random seeds are only used if none of those yields a safe path.
    For each set of goal solutions, direct paths are checked before the
    (more expensive to build) detours.

    With `approach` (base-frame unit vector, e.g. into a surface) the goal also
    aims the tool axis along it: only goals within angle_slack_deg of the best
    aim found (and within max_angle_deg, if given) are used, so a shorter path
    never costs perpendicularity.

    Returns dict(waypoints=[q, ...] (sparse corners, execute with densify),
    kind=str, q_goal=q, angle_deg=float) or None if no safe path was found.
    """
    rng = rng if rng is not None else np.random.default_rng()
    target = np.asarray(target, dtype=float)
    q_start = np.asarray(q_start, dtype=float)
    seeds = [q_start] + [s for s in (q_prev_goal, q_home) if s is not None]
    q_back = False  # not computed yet

    for use_random in (False, True):
        sols = _goal_solutions(chain, target, [] if use_random else seeds,
                               n_random if use_random else 0, rng, approach)
        sols = [(g, a) for g, a in sols if model.violation(g) <= 0]
        if approach is not None and sols:
            limit = min(a for _, a in sols) + np.radians(angle_slack_deg)
            if max_angle_deg is not None:
                limit = min(limit, np.radians(max_angle_deg))
            sols = [(g, a) for g, a in sols if a <= limit]
        if not sols:
            continue
        angle_of = {id(g): a for g, a in sols}
        goals = [g for g, _ in sols]
        plan = _first_safe(model, [("direct", [q_start, g], g) for g in goals])
        if plan is None:
            if q_back is False:
                q_back = _retreat_pose(chain, model, q_start, retreat)
            detours = [(kind, wps, g) for g in goals
                       for kind, wps in _detour_paths(chain, model, q_start, q_back, g, target,
                                                      q_home, retreat)]
            plan = _first_safe(model, detours)
        if plan:
            plan["angle_deg"] = float(np.degrees(angle_of[id(plan["q_goal"])]))
            return plan
    return None


def plan_contact(chain, model, q_start, point, normal, standoff=0.05, offset=0.005,
                 q_home=None, q_prev_goal=None, max_angle_deg=None, angle_slack_deg=2.0,
                 min_standoff=0.02, n_random=6, rng=None):
    """Plan a perpendicular touch of `point` on a surface with outward `normal`
    (base frame, pointing from the surface toward the robot).

    The contact pose (tip at point + offset * normal, tool axis along -normal as
    well as the arm allows) is solved first, since that is where the aim
    matters; the pre-contact pose follows from it by a straight line back out to
    `standoff` (shorter, down to min_standoff, where joint limits stop it), so
    the final approach is a pure move along the normal. Then the transit to the
    pre-contact pose is planned around the wall.

    Returns dict(transit, approach, retreat: plans as from plan_to_joints /
    plan_line; q_pre, q_contact, angle_deg at contact, standoff_m) or None.
    """
    rng = rng if rng is not None else np.random.default_rng()
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    point = np.asarray(point, dtype=float)
    q_start = np.asarray(q_start, dtype=float)
    seeds = [q_start] + [s for s in (q_prev_goal, q_home) if s is not None]
    for use_random in (False, True):
        sols = _goal_solutions(chain, point + offset * n, [] if use_random else seeds,
                               n_random if use_random else 0, rng, -n)
        sols = [(g, a) for g, a in sols if model.violation(g) <= 0]
        if not sols:
            continue
        limit = min(a for _, a in sols) + np.radians(angle_slack_deg)
        if max_angle_deg is not None:
            limit = min(limit, np.radians(max_angle_deg))
        for q_c, a in sorted((s for s in sols if s[1] <= limit), key=lambda s: s[1]):
            out = plan_line(chain, model, q_c, point + standoff * n, -n,
                            min_length=max(0.0, min_standoff - offset))
            if out is None:
                continue
            q_pre = out["q_goal"]
            transit = plan_to_joints(chain, model, q_start, q_pre)
            if transit is None:
                continue
            approach = dict(out, waypoints=out["waypoints"][::-1], q_goal=q_c)
            return dict(transit=transit, approach=approach, retreat=out, q_pre=q_pre,
                        q_contact=q_c, angle_deg=float(np.degrees(a)),
                        standoff_m=offset + out["length_m"])
    return None


def plan_line(chain, model, q_start, p_end, approach=None, step_m=0.005,
              max_jump_deg=10.0, min_length=None):
    """Straight Cartesian tip move from the current tip position to p_end (e.g.
    from a contact point back out along the surface normal), holding the tool
    axis on `approach` as well as the arm allows.

    IK is solved every step_m (halved, down to step_m / 16, where the joints move
    fast), each seeded from the previous solution so the arm stays on one
    branch. A step that misses its point by more than 1 mm (joint limits) or
    still needs more than max_jump_deg on a joint (branch flip) ends the line:
    it is refused unless min_length is given and at least that much was covered,
    in which case the shorter line is returned. Refused too if the path is not
    wall-safe under `model`.

    Returns dict(waypoints, kind="line", q_goal, angle_deg = worst along the
    line, length_m) or None.
    """
    q = np.asarray(q_start, dtype=float)
    p0 = chain.fk(q)[:3, 3]
    p_end = np.asarray(p_end, dtype=float)
    total = float(np.linalg.norm(p_end - p0))
    wps, worst = [q], 0.0 if approach is None else tool_angle(chain, q, approach)
    s, ds = 0.0, min(step_m, total)
    while s < total - 1e-9:
        s_next = min(total, s + ds)
        p = p0 + (p_end - p0) * (s_next / total)
        if approach is None:
            q_next, _, err = ik(chain, p, q0=q, restarts=1)
            angle = 0.0
        else:
            # Few iterations: the aim may drift a little per step but cannot
            # swing the wrist around between two neighbouring points.
            q_next, _, err, angle = ik_approach(chain, p, approach, q0=q, restarts=1,
                                                pose_seed=False, max_iters=20)
        jump = np.max(np.abs(q_next - q))
        if err <= 1e-3 and jump > np.radians(max_jump_deg) and ds > step_m / 16:
            ds /= 2
            continue
        if err > 1e-3 or jump > np.radians(max_jump_deg):
            if min_length is None or s < min_length:
                return None
            break
        worst = max(worst, angle)
        wps.append(q_next)
        q, s, ds = q_next, s_next, min(step_m, ds * 2)
    if model is not None and not model.check_path(wps):
        return None
    return dict(waypoints=wps, kind="line", q_goal=wps[-1], angle_deg=float(np.degrees(worst)),
                length_m=s)


def plan_to_joints(chain, model, q_start, q_goal, retreat=DEFAULT_RETREAT):
    """Plan a wall-safe joint path to a given joint configuration (e.g. home).
    Same return value as plan_to_target, or None."""
    q_start, q_goal = np.asarray(q_start, dtype=float), np.asarray(q_goal, dtype=float)
    plan = _first_safe(model, [("direct", [q_start, q_goal], q_goal)])
    if plan:
        return plan
    q_back = _retreat_pose(chain, model, q_start, retreat)
    goal_pos = chain.fk(q_goal)[:3, 3]
    detours = _detour_paths(chain, model, q_start, q_back, q_goal, goal_pos, None, retreat)
    return _first_safe(model, [(kind, wps, q_goal) for kind, wps in detours])


# --------------------------------------------------------------- self-test


def _self_test():
    """Synthetic wall in front of the arm: plan from a folded pose to random points
    on the wall and verify every densified waypoint is clear and the tip arrives."""
    chain = Chain()
    q_home = np.radians([3.7, 4.0, 94.5, -91.3, -90.8])  # calibration/home_pose.json
    wall = Wall(normal=[-1.0, 0.0, 0.0], point=[0.30, 0.0, 0.0])
    model = ArmCollisionModel(chain, wall)
    rng = np.random.default_rng(0)

    trials, planned, safe, reached, kinds = 30, 0, 0, 0, {}
    q = q_home.copy()
    naive_hits = 0
    for _ in range(trials):
        target = wall.project([0.3, rng.uniform(-0.12, 0.12), rng.uniform(0.02, 0.25)])
        target = target + 0.01 * wall.n  # 1 cm standoff
        # What the old per-target IK + straight joint move would have done:
        q_naive, ok, _ = ik(chain, target, q0=q, restarts=1)
        if ok and not model.check_path([q, q_naive]):
            naive_hits += 1

        plan = plan_to_target(chain, model, q, target, q_home=q_home, rng=rng)
        if plan is None:
            continue
        planned += 1
        kinds[plan["kind"]] = kinds.get(plan["kind"], 0) + 1
        path = densify(plan["waypoints"])
        if all(model.violation(p) <= 1e-4 for p in path):
            safe += 1
        if np.linalg.norm(chain.fk(path[-1])[:3, 3] - target) < 0.005:
            reached += 1
        q = path[-1]

    print(f"wall self-test: {planned}/{trials} planned, {safe} collision-free, "
          f"{reached} reached; path kinds {kinds}; naive IK path would hit the wall "
          f"{naive_hits} times")
    return planned == safe == reached and planned >= trials * 0.8


def _tracker_self_test():
    """Synthetic depth clouds of a wall moving toward the arm (plus a floor and the
    arm's own points): the tracker must follow it, and once the wall pushes into
    the arm's clearance, a plan must exist that backs the arm out."""
    import time

    chain = Chain()
    R = np.array([[0.067, 0.028, 0.997], [0.998, 0.010, -0.068], [-0.012, 0.9995, -0.028]])
    t = np.array([0.054, -0.034, -0.060])
    rng = np.random.default_rng(1)
    q = np.radians([0.0, 20.0, 70.0, -60.0, -90.0])
    tip = chain.fk(q)[:3, 3]

    def cloud(x_wall, tilt):
        n = np.array([-np.cos(tilt), -np.sin(tilt), 0.0])
        yz = np.c_[rng.uniform(-0.2, 0.2, 4000), rng.uniform(-0.15, 0.15, 4000)]
        wall = np.c_[x_wall - np.tan(tilt) * yz[:, 0], yz] + rng.normal(0, 0.002, (4000, 1)) * n
        floor = np.c_[rng.uniform(0.05, x_wall, 6000), rng.uniform(-0.3, 0.3, 6000),
                      np.full(6000, -0.12)]
        arm = arm_skeleton(chain, q)[0]
        arm = np.repeat(arm, 20, axis=0) + rng.normal(0, 0.008, (len(arm) * 20, 3))
        pts = np.vstack([wall, floor, arm])
        return (pts - t) @ R, np.array([x_wall, 0.0, 0.0]), tilt

    tracker = WallTracker(R, t)
    worst, times = 0.0, []
    x0 = tip[0] + 0.05
    for k in range(60):
        x_wall, tilt = x0 - 0.001 * k, np.radians(0.1 * k)  # 3 cm/s and 3 deg/s at 30 Hz
        pts_cam, p_true, tilt = cloud(x_wall, tilt)
        anchor = (p_true - t) @ R if k == 0 else None  # target only seen on the first frame
        t0 = time.time()
        wall = tracker.update(pts_cam, anchor, arm_skeleton(chain, q)[0])
        times.append(time.time() - t0)
        if wall is None:
            print(f"tracker lost the wall at frame {k}")
            return False
        # Error at a wall point 10 cm to the side, so the tilt estimate counts too.
        worst = max(worst, abs(wall.distance([x_wall - 0.1 * np.tan(tilt), 0.1, 0.0])))
    print(f"tracker self-test: worst offset error {worst * 1000:.1f} mm, "
          f"update {np.median(times) * 1000:.1f} ms median")

    model = ArmCollisionModel(chain, tracker.wall)
    v = model.violation(q)
    escape = plan_to_target(chain, model, q, tip + DEFAULT_RETREAT * tracker.wall.n, rng=rng)
    ok = escape is not None and model.violation(densify(escape["waypoints"])[-1]) <= 0
    print(f"wall pushed to {model.wall.distance(tip) * 1000:.0f} mm from the tip "
          f"(violation {v * 1000:.0f} mm): escape plan {'found' if ok else 'NOT found'}")
    return worst < 0.004 and v > 0 and ok


def _contact_self_test():
    """Perpendicular contact on a grid of wall points: transit to a pre-contact pose
    up to 5 cm out along the normal, a straight line in to 5 mm from the wall,
    back out. Two wall distances, the closer one cramped for the low points."""
    import time

    chain = Chain()
    q_home = np.radians([3.7, 4.0, 94.5, -91.3, -90.8])
    standoff, offset = 0.05, 0.005
    rng = np.random.default_rng(0)
    ok = total = 0
    times = []
    for x_wall in (0.28, 0.32):
        wall = Wall(normal=[-1.0, 0.0, 0.0], point=[x_wall, 0.0, 0.0])
        model = ArmCollisionModel(chain, wall, tip_clearance=offset / 2)
        approach = -wall.n
        q = q_home.copy()
        print(f"  wall at x={x_wall:.2f} m:")
        for y in (-0.05, 0.0, 0.05):
            for z in (0.06, 0.12, 0.18):
                total += 1
                point = np.array([x_wall, y, z])
                t0 = time.time()
                plan = plan_contact(chain, model, q, point, wall.n, standoff, offset,
                                    q_home=q_home, max_angle_deg=20.0, rng=rng)
                times.append(time.time() - t0)
                if plan is None:
                    print(f"    y={y:+.2f} z={z:.2f}: no plan")
                    continue
                path = (plan["transit"]["waypoints"] + plan["approach"]["waypoints"][1:]
                        + plan["retreat"]["waypoints"][1:])
                safe = all(model.violation(p) <= 1e-4 for p in densify(path))
                safe &= bool(np.allclose(path[0], q) and np.allclose(
                    plan["approach"]["waypoints"][0], plan["transit"]["waypoints"][-1]))
                err = np.linalg.norm(chain.fk(plan["q_contact"])[:3, 3] - (point + offset * wall.n))
                ang = np.degrees(tool_angle(chain, plan["q_contact"], approach))
                floor = np.degrees(np.arctan2(abs(y), x_wall))
                good = safe and err < 0.002 and ang <= floor + 5.0
                ok += good
                print(f"    y={y:+.2f} z={z:.2f}: {'ok ' if good else 'BAD'} safe={safe} "
                      f"contact err {err * 1000:.1f} mm, axis {ang:4.1f} deg "
                      f"(5-DOF floor {floor:4.1f}), standoff {plan['standoff_m'] * 100:.1f} cm")
                q = plan["q_pre"]
    print(f"contact self-test: {ok}/{total} ok, plan time median "
          f"{np.median(times) * 1000:.0f} ms, max {np.max(times) * 1000:.0f} ms")
    return ok >= total - 2


if __name__ == "__main__":
    sys.exit(0 if (_self_test() & _tracker_self_test() & _contact_self_test()) else 1)
