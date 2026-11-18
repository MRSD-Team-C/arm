# Autonomous wall hold + contact: design plan

> **Status: proposal for team discussion. Nothing here is implemented yet.**
> Branch `wall-hold-plan`, based on `recalib-pan-link` (2026-11-18).
> Related repos: `Flying-Hand-PX4` (flight controller firmware), `VIO_PX4` branch `vio-as-gps` (state estimation).

---

## 1. Problem

Today the demo works like this: a pilot flies the drone up to the target wall, switches to **Position hold**, and `rod_servo` makes contact. Position hold is not steady enough. The drone drifts a few centimeters forward/back and left/right. That causes two problems:

- the wall goes in and out of the arm's reach;
- the tag board can drift out of the D435's view.

`rod_servo` already follows a moving wall, but only within its limits: it backs out on a jump of more than 5 cm or 10°, and it gives up on targets out of reach.

**Goal:** close the loop on the drone using what the arm's camera already measures, so the drone itself keeps:

- **x**: the wall within **0.30–0.50 m of the arm base**;
- **y**: the tag board inside the camera's view.

Then make the whole demo hands-off:

```
takeoff → fly to a waypoint near the wall → hold at the wall → arm makes contact → contact done → back off → return to launch
```

### Non-goals (for this version)

- No yaw, height or attitude control from vision. Height stays on PX4 (downward lidar or barometer), and yaw is fixed by the mission waypoint.
- No force control. Stiffness comes from PX4's position loop; the arm limits force through its servo torque limits.
- No changes to PX4 firmware or to the VIO bridge's safety logic.
- No autonomous target choice beyond a configured circle (C1 by default).

---

## 2. Requirements (agreed)

| # | Requirement | Value |
|---|---|---|
| R1 | Axes controlled by the wall loop | **x** (distance to the wall) and **y** (sideways) only |
| R2 | Distance reference | **From the arm base**, the same reference as `ahead_m` and `NEAR_WALL_M` |
| R3 | Allowed distance band | **0.30–0.50 m**, target 0.40 m |
| R4 | Sideways goal | Keep the tag board in the D435's view; no full centering needed |
| R5 | During contact | The drone holds position **stiffly**; arm torque is limited |
| R6 | Contact done | Arm at contact for a **dwell time** (tunable, **2.0 s** default), judged by IK/FK. There is no force/torque sensor |
| R7 | Autonomy | Mission takeoff and waypoint → wall hold → contact → retreat → RTL |
| R8 | Validation | In PX4 Gazebo SITL first, then on the bench, then in flight |
| R9 | Safety | The pilot can always take over. The VIO link and the VIO camera stay untouched |

---

## 3. Current system (what we build on)

| Subsystem | Where | Facts that matter here |
|---|---|---|
| Airframe and controller | `Flying-Hand-PX4`, `6100_hexa_tilt_x` (sim: `6101_gz_hexa_scorpion`) | Hexarotor with **fixed 30°-tilted rotors**, `CA_AIRFRAME 7` (full 6-DOF control). The AirLab omni position controller (`OMNI_ATT_MODE 2`, zero tilt) converts the desired acceleration into **sideways thrust with the body level**. **Offboard setpoints go through this same path**, so no firmware change is needed. `MPC_HOLD_MAX_XY 0.25`. |
| State estimation | `VIO_PX4` @ `vio-as-gps` | cuVSLAM on the **rear D456** → `vio_px4_gps_bridge` → **`HIL_GPS` at 10 Hz**. Latitude/longitude only (`EKF2_GPS_CTRL=1`); height from rangefinder or baro; heading from compass. The bridge **exclusively owns the FTDI cable → TELEM2** and uses component ID 191. If VIO is bad, it stops sending and PX4 may fall back to the Here GNSS. |
| Arm and vision | this repo, `real/rod_servo.py` | Owns the **front D435** (pinned by serial). Fits the wall plane from depth every frame (`WallTracker`, arm points removed) and computes `ahead_m` (median depth, base-referenced) and the tag-board pose. Status goes to the ground station over UDP 5005 about every 0.5 s. The arm's MAVLink trigger uses component ID 192 on `ARM_MAVLINK_URL`. |
| Operator | `real/ground_station.py` over Herelink | START, a click to pick the target, STOP. Only **one** client per `remote_link` port (it replies to the last sender). |

**Likely cause of the drift.** PX4 fuses only VIO *position*, at 10 Hz, as if it were GPS: GPS delay and noise settings apply, and there is no velocity input. That makes the horizontal velocity estimate soft, which commonly shows up as small back-and-forth motion in hold. Tuning the estimator (`EKF2_GPS_DELAY`, the noise settings, the `MPC_XY_*` gains) is worth doing alongside this plan, but this plan does not depend on it.

---

## 4. Approach in one paragraph

A new process, **`real/wall_hold.py`**, runs on the Jetson next to `rod_servo`.
- It reads a **fast wall/tag/arm-state message** (about 30 Hz) that `rod_servo` sends over localhost UDP. `rod_servo` already computes all of it.
- It flies the vehicle over **MAVLink**: upload and start the mission, then **Offboard** position setpoints, then **RTL**.
- It drives the arm through a **local autonomy command port** on `rod_servo`: start, select C1, release.

In Offboard, the setpoint is the position latched when the hold starts, plus slow corrections computed in the wall's frame. PX4's own position loop (fast, VIO-based) provides the stiffness; the wall loop only removes slow drift and keeps the board in view.

---

## 5. Architecture

```mermaid
flowchart LR
  subgraph Jetson["Jetson Orin Nano"]
    direction TB
    subgraph VIO["VIO stack (unchanged)"]
      D456["Rear D456"] --> CUVSLAM["cuVSLAM<br/>(Isaac ROS container)"]
      CUVSLAM --> BRIDGE["vio_px4_gps_bridge<br/>compid 191"]
    end
    subgraph ARM["arm container (this repo)"]
      D435["Front D435"] --> ROD["rod_servo<br/>(under arm_guard)"]
      ROD -- "SO-101 bus" --> SERVOS["Rod arm"]
      ROD -- "state ~30 Hz<br/>udp 127.0.0.1:5007 (NEW)" --> WH
      WH["wall_hold (NEW)<br/>compid 193"] -- "start / select_id / release<br/>udp 127.0.0.1:5006 (NEW)" --> ROD
      TRIG["mavlink_trigger<br/>compid 192"] --- ROD
    end
    ROUTER["mavlink-router (NEW)<br/>on the arm's FC port"]
    WH <--> ROUTER
    TRIG <--> ROUTER
  end
  BRIDGE <-- "FTDI → TELEM2<br/>(exclusive)" --> FC["Cube Orange+<br/>PX4 omni fork"]
  ROUTER <-- "2nd FC port<br/>(ARM_MAVLINK_URL)" --> FC
  ROD <-- "udp 5005 + H.264 5600<br/>Herelink" --> GS["Ground station<br/>(monitor + override)"]
  RC["RC transmitter<br/>safety pilot"] --> FC
```

**Process boundaries**

- `rod_servo` keeps sole ownership of the D435 and the arm. It gains two small outputs/inputs (§9). The wall estimate is computed only once.
- `wall_hold` is the only process that sends flight commands. If it crashes, PX4's Offboard-loss failsafe takes over (§11).
- If `rod_servo` dies, `wall_hold` sees its state messages go stale and fails safe.
- Neither process touches the VIO FTDI cable or the D456. Both repos already enforce this.

### MAVLink topology options

| Option | How | Pros / cons |
|---|---|---|
| **A (preferred)** | `mavlink-router` owns the arm's FC port (`ARM_MAVLINK_URL` today, e.g. TELEM1 or USB); `mavlink_trigger` and `wall_hold` connect to it over local UDP | One cable, any number of clients, VIO isolated. Adds a small daemon |
| B | A separate third FC port just for `wall_hold` | Full isolation; uses up a port and needs extra wiring |
| C | Route everything through the VIO bridge's port | ❌ Rejected: the bridge requires exclusive ownership |

Component IDs: VIO bridge **191**, arm trigger **192**, wall_hold **193**. All use the vehicle's system ID (`MAV_SYS_ID`).

---

## 6. Mission flow

```mermaid
flowchart TD
  A([Operator: VIO up, global origin verified,<br/>rod_servo running, wall_hold armed-ready]) --> B[wall_hold uploads mission:<br/>TAKEOFF + WAYPOINT ~1.0-1.2 m from wall,<br/>yaw facing the wall]
  B --> C{Pre-flight checks pass?<br/>VIO GPS live, home set,<br/>rod_servo state fresh, arm at home}
  C -- no --> C1[Refuse to start, report reason] --> Z([Stop])
  C -- yes --> D[Pilot arms, switches to MISSION<br/>or wall_hold starts mission]
  D --> E[PX4 AUTO.MISSION:<br/>takeoff, fly to waypoint]
  E --> F{Last waypoint reached?<br/>MISSION_ITEM_REACHED}
  F -- no --> E
  F -- yes --> G[Stream setpoint = current position<br/>for >= 1 s, then request OFFBOARD]
  G --> H{Board + wall acquired<br/>within acquire timeout?}
  H -- no --> R[RTL]
  H -- yes --> I[APPROACH: creep toward the wall<br/>until d in 0.40 ± 0.05 m, stable 1 s]
  I --> J[HOLD: wall loop active<br/>send arm start + select_id C1]
  J --> K{Arm reports contact_done<br/>within contact timeout?}
  K -- no --> L[Send release]
  K -- yes --> L
  L --> M{Arm at home?}
  M -- "yes / timeout" --> N[RETREAT: back off to ~1.0 m]
  N --> R[Request AUTO.RTL]
  R --> S([PX4 returns and lands])
```

---

## 7. wall_hold state machine

```mermaid
stateDiagram-v2
  [*] --> IDLE
  IDLE --> MISSION: start (pre-checks ok)
  MISSION --> ACQUIRE: last waypoint reached
  ACQUIRE --> APPROACH: board seen and wall valid
  ACQUIRE --> RTL: acquire timeout
  APPROACH --> HOLD: d within band for t_settle
  HOLD --> CONTACT: arm reports reached
  CONTACT --> RELEASE: contact_done or contact timeout
  HOLD --> RELEASE: arm gave up (CAN'T PLAN)
  RELEASE --> RETREAT: arm at home (or home timeout)
  RETREAT --> RTL: d >= d_retreat
  RTL --> [*]

  APPROACH --> SAFE_HOLD: failsafe
  HOLD --> SAFE_HOLD: failsafe
  CONTACT --> SAFE_HOLD: failsafe
  SAFE_HOLD --> RETREAT: condition persists > t_fs
  SAFE_HOLD --> HOLD: condition cleared (not from CONTACT)

  note right of SAFE_HOLD
    freeze corrections (hold latched setpoint),
    send arm release, see section 11
  end note
```

| State | Drone | Arm (via autonomy port) |
|---|---|---|
| MISSION | PX4 flies the mission; wall_hold only watches | home, not started |
| ACQUIRE | Offboard, setpoint = latched position | `start` (wall acquired, no target yet) |
| APPROACH | x correction toward 0.40 m at ≤ 0.10 m/s; y keep-in-view | home |
| HOLD | full wall loop (x and y) | `select_id C1` once the drone is settled |
| CONTACT | x hold only, rate ≤ 0.02 m/s; y frozen unless the board nears the image edge | following the target, at contact |
| RELEASE | as CONTACT | `release` → back out → home |
| RETREAT | move out to `d_retreat` at ≤ 0.15 m/s | home |
| RTL | PX4 `AUTO.RTL` | home |

---

## 8. Control law

### 8.1 Frames

- **Wall frame** (from `rod_servo`'s `WallTracker`, in the **arm base** frame): unit normal **n̂** pointing out of the wall toward the drone, and a point **p₀** on the wall.
  - Distance from the base: `d = n̂ · (0 − p₀)`, the signed distance of the base origin.
  - `ahead_m` is the fallback when no plane fit is available.
- **Base → body**: a fixed mounting transform from the arm base to the drone body (FRD). **New calibration item**: it doesn't exist today; measure it once from CAD or by hand.
- **Body → local NED**: rotate by the vehicle's yaw only, since the omni controller keeps the body level.

### 8.2 Setpoint

When Offboard starts, latch the vehicle's position `p_L` and yaw `ψ_L`. Each tick (30 Hz):

```
e_x = d − d_ref                         # + = too far
e_y = lateral offset of the board centre in the wall plane, only outside the keep-in zone

Δx ← Δx + clamp(k_x · dz(e_x, δ_x), ±v_x,max) · dt      # dz = deadband
Δy ← Δy + clamp(k_y · e_y,          ±v_y,max) · dt

u_wall = −n̂_body · Δx + t̂_body · Δy     # t̂ = wall tangent, horizontal
p_sp   = p_L + R(ψ_L) · u_wall           # sent as SET_POSITION_TARGET_LOCAL_NED
ψ_sp   = ψ_L
```

- The corrections build up slowly, by integration, so PX4 still sees a smooth, nearly fixed target.
- Using **n̂** rather than the body's forward axis means a small yaw misalignment doesn't turn distance corrections into sideways motion.
- A **slew limit** on `p_sp` (‖Δp_sp‖ ≤ v_max·dt) guards against a bad frame.

### 8.3 Keep-in-view (y)

```mermaid
flowchart LR
  A["board centre u in image, normalised -1..1"] --> B{"abs u &lt; 0.5?<br/>inner 50 %"}
  B -- yes --> C["e_y = 0<br/>no lateral motion"]
  B -- no --> D["e_y = lateral offset of board centre<br/>in metres, from the board pose"]
  D --> E{state == CONTACT?}
  E -- yes --> F{"abs u &gt; 0.8?"}
  F -- no --> C
  F -- yes --> G[allow slow correction<br/>v_y,max = 0.02 m/s]
  E -- no --> H[normal correction<br/>v_y,max = 0.10 m/s]
```

At 0.40 m the D435's colour view (69° horizontal) spans about 0.55 m of wall. Holding the board centre within the inner half keeps the tags in view, with margin for drift.

### 8.4 Parameters (initial values; all tunable)

| Parameter | Default | Notes |
|---|---|---|
| `d_ref` | 0.40 m | middle of R3 |
| `δ_x` (deadband) | 0.03 m | no correction within ±3 cm |
| `k_x`, `k_y` | 0.5 s⁻¹ | outer loop about 0.08 Hz, well below PX4's position loop |
| `v_x,max` approach / hold / contact | 0.10 / 0.05 / 0.02 m/s | contact rate ≪ the arm's `--follow-m` 5 mm per 0.2 s re-aim |
| `v_y,max` hold / contact | 0.10 / 0.02 m/s | |
| `d_min_push` | 0.30 m | below this: x correction at `v_x,max` (approach rate) regardless of state |
| `d_abort` | 0.25 m | below this: RELEASE + RETREAT immediately |
| `d_retreat` | 1.00 m | |
| `t_settle` | 1.0 s | in band before HOLD and before selecting the target |
| `dwell_s` | 2.0 s | contact-done dwell (R6) |
| `t_acquire`, `t_contact` | 10 s, 30 s | timeouts |
| setpoint rate | 30 Hz | PX4 needs > 2 Hz; `COM_OF_LOSS_T` 0.5 s |

Why stiffness comes from PX4, not from the wall loop: the depth plane arrives at 30 Hz with some latency, while PX4's position/velocity loop runs much faster on IMU-propagated VIO. Letting PX4 hold a nearly constant target and using the wall loop only for slow corrections avoids feeding depth noise into the thrust.

---

## 9. Changes to `rod_servo` (this repo)

### 9.1 Local autonomy command port (new)

A second `remote_link` robot-side endpoint bound to **`127.0.0.1:5006`** (`--auto udp:127.0.0.1:5006`), so the ground station's single-peer link on 5005 is untouched.

- It accepts `start`, `stop`, `select_id`, `release`, `reset_wall`.
- Commands from both links are merged in the main loop. **`stop` from either side always wins.** The ground station can override at any time.
- A heartbeat timeout on this link means **release + home**, the same as the ground link.
- Its acknowledgements return in its own status reply.

### 9.2 Fast state message (new)

One JSON datagram **per loop tick** to `127.0.0.1:5007` (`--state-out udp:127.0.0.1:5007`), fire-and-forget:

```json
{
  "t": 1731950000.123,        "seq": 18234,
  "wall_valid": true,         "wall_n": [nx, ny, nz],  "wall_p0": [x, y, z],   // arm base frame, m
  "ahead_m": 0.412,           "d_base_m": 0.405,
  "board_visible": true,      "board_uv": [0.12, -0.05],                        // normalised image coords
  "board_c_base": [x, y, z],  "tags_n": 3,             "disagree": false,
  "arm_state": "contact",     "target": "C1",          "reached": true,
  "at_home": false,           "contact_ok_s": 1.35,    "contact_done": false,
  "alert": null
}
```

### 9.3 Contact-done (new): FK-verified dwell

Today `seq.reached` only means *the commanded path finished*. With torque limits the arm can stall short of the wall while `reached` is already true. The rule below adds checks on the joint readings, reusing the math from `_log_settled`:

```mermaid
flowchart TD
  A[tick] --> B{state == contact<br/>and reached?}
  B -- no --> R[contact timer = 0]
  B -- yes --> C[FK of measured joints<br/>→ rod face pose T]
  C --> D{"gap = wall.distance(face)<br/>≤ contact_offset + tol_gap?"}
  D -- no --> R
  D -- yes --> E{"axis angle to −n̂<br/>≤ tol_axis?"}
  E -- no --> R
  E -- yes --> F{wall trusted and<br/>tags agree with depth?}
  F -- no --> R
  F -- yes --> G[contact timer += dt]
  G --> H{"timer ≥ dwell_s?"}
  H -- no --> A
  H -- yes --> I["contact_done = true<br/>log contact done + gap, axis"]
  R --> A
```

New flags: `--dwell-s 2.0`, `--contact-gap-tol 0.010`, `--contact-axis-tol-deg 10`, `--contact-timeout-s 30`.

> **Open point: actual touching.** With `--contact-offset 0.008` the arm aims to stop 8 mm *off* the wall, so FK can confirm "at the planned pose", not "touching". If the demo must touch, either set the offset to about 0 or slightly negative (the torque limit caps the force), or add a load check from the STS3215 servos' own current/load readings. See §14.

### 9.4 New process `real/wall_hold.py`

- Python with **pymavlink**, the same stack as `mavlink_trigger` and the VIO bridge; no new heavy dependency. MAVSDK-Python is the alternative if mission handling grows.
- Runs in the same Docker image as a new `compose.yaml` service `wall-hold` (`network_mode: host`, never auto-start).
- Offline `--self-test` (simulated vehicle and wall), following the repo's convention.

---

## 10. MAVLink usage (wall_hold, component 193)

| Purpose | Messages / commands |
|---|---|
| Liveness | send `HEARTBEAT` (type `ONBOARD_CONTROLLER`) at 1 Hz; watch the autopilot's `HEARTBEAT` |
| Mission | `MISSION_COUNT` / `MISSION_REQUEST_INT` / `MISSION_ITEM_INT` / `MISSION_ACK`; progress from `MISSION_CURRENT`, `MISSION_ITEM_REACHED` |
| Mode switch | `COMMAND_LONG MAV_CMD_DO_SET_MODE`, base mode `CUSTOM_MODE_ENABLED`; PX4 custom modes: **MISSION** main 4 / sub 4, **OFFBOARD** main 6, **RTL** main 4 / sub 5; confirm with `COMMAND_ACK` and `HEARTBEAT.custom_mode` |
| Setpoints | `SET_POSITION_TARGET_LOCAL_NED`, `MAV_FRAME_LOCAL_NED`, position + yaw (velocity, acceleration and yaw rate masked out), 30 Hz |
| Vehicle state | `LOCAL_POSITION_NED`, `ATTITUDE`, `EXTENDED_SYS_STATE`, `SYS_STATUS`, `ESTIMATOR_STATUS` (requested with `MAV_CMD_SET_MESSAGE_INTERVAL`) |
| VIO health | `GPS_RAW_INT` / `GPS2_RAW` freshness for the HIL_GPS instance; `STATUSTEXT` containing `VIO GPS:` |
| Pilot takeover | `HEARTBEAT.custom_mode` no longer OFFBOARD → wall_hold stops commanding immediately |

---

## 11. Failsafes

```mermaid
flowchart TD
  T[every tick] --> M{PX4 mode still OFFBOARD?}
  M -- no --> P[Pilot or PX4 took over:<br/>stop setpoints, send arm release,<br/>state = IDLE]
  M -- yes --> V{VIO HIL_GPS fresh<br/>and EKF position valid?}
  V -- no --> Q["SAFE_HOLD + arm release<br/>if &gt; 2 s: RETREAT on wall depth only,<br/>then hand to pilot / Position"]
  V -- yes --> S{"rod_servo state fresh<br/>age &lt; 0.3 s?"}
  S -- no --> Q2["SAFE_HOLD, hold latched setpoint<br/>if &gt; 1 s: RETREAT"]
  S -- yes --> W{wall_valid?}
  W -- no --> Q3["freeze Δx, if &gt; 1 s: SAFE_HOLD"]
  W -- yes --> D{"d &lt; d_abort 0.25 m?"}
  D -- yes --> X[release arm + RETREAT now]
  D -- no --> B{board visible?}
  B -- "no for &gt; 0.5 s" --> Y["freeze Δy, keep x hold<br/>if &gt; 3 s: release + RETREAT"]
  B -- yes --> OK[normal control]
```

| Event | Response | Layer |
|---|---|---|
| Pilot flips the mode switch or moves the sticks | PX4 leaves Offboard (`COM_RC_OVERRIDE`); wall_hold stops commanding and releases the arm | PX4 + wall_hold |
| wall_hold crashes or stops sending | PX4 `COM_OF_LOSS_T` (0.5 s) → `COM_OBL_RC_ACT` = **Position** (or Hold); the arm's autonomy-link timeout → release + home | PX4 + rod_servo |
| rod_servo crashes | `arm_guard` brings the arm home; wall_hold sees stale state → SAFE_HOLD → RETREAT | arm_guard + wall_hold |
| VIO quarantine (HIL_GPS stops) | SAFE_HOLD, arm release, RETREAT using wall depth only, then hand back. PX4 may fall back to Here GNSS, which is unreliable near walls or indoors | wall_hold + PX4 |
| Too close (< 0.25 m from the base) | Release + RETREAT immediately | wall_hold |
| Board lost | Freeze y; after 3 s release + RETREAT | wall_hold (+ rod_servo's own lost-board logic) |
| Contact never confirmed | After `t_contact`, release → RETREAT → RTL | wall_hold |
| FC link lost (arm's port) | Existing `mavlink_trigger` stop → arm home; PX4 Offboard loss → Position | existing |
| Ground station STOP | Arm home (wins over autonomy); wall_hold sees `at_home` + not started → RETREAT → RTL | rod_servo + wall_hold |

---

## 12. End-to-end sequence

```mermaid
sequenceDiagram
  autonumber
  participant OP as Operator / pilot
  participant WH as wall_hold
  participant PX as PX4 (Cube)
  participant RS as rod_servo
  participant GS as Ground station

  OP->>WH: start (VIO live, origin verified)
  WH->>PX: upload mission (takeoff, wall waypoint)
  OP->>PX: arm + MISSION (or WH sets mode)
  PX-->>WH: MISSION_ITEM_REACHED (last)
  loop 30 Hz from here on
    WH->>PX: SET_POSITION_TARGET_LOCAL_NED
    RS-->>WH: state (wall, board, arm)
  end
  WH->>PX: DO_SET_MODE OFFBOARD
  PX-->>WH: ACK, mode = OFFBOARD
  WH->>RS: start
  Note over WH: ACQUIRE → APPROACH → HOLD (d ≈ 0.40 m, settled)
  WH->>RS: select_id C1
  RS-->>GS: status (reached …)
  RS-->>WH: arm_state = contact, reached
  Note over RS: FK-verified dwell 2 s
  RS-->>WH: contact_done = true
  WH->>RS: release
  RS-->>WH: at_home = true
  Note over WH: RETREAT to 1.0 m
  WH->>PX: DO_SET_MODE AUTO.RTL
  PX-->>OP: returns and lands
```

---

## 13. PX4 parameters to review (no firmware change)

| Parameter | Proposed | Why |
|---|---|---|
| `COM_OF_LOSS_T` | 0.5 s | Offboard loss detection |
| `COM_OBL_RC_ACT` | Position mode (or Hold) | What happens when Offboard is lost |
| `COM_RC_OVERRIDE` | enable for Offboard | Moving the sticks takes over |
| `MAV_n_CONFIG` / `SER_TELn_BAUD` | arm port at 921600 | Second MAVLink instance for `ARM_MAVLINK_URL` |
| `MPC_XY_VEL_MAX`, `MPC_ACC_HOR` | review | Bound Offboard motion near the wall |
| `OMNI_ATT_MODE` / `OMNI_DFC_MAX_THR` | 2 / 0.20 (unchanged) | Level sideways thrust; check that the sideways force headroom covers the corrections |
| `EKF2_GPS_DELAY`, `EKF2_GPS_P_NOISE`, `MPC_XY_P`, `MPC_XY_VEL_*` | tune from logs | Reduce the root-cause drift (optional, parallel work) |

> **Check the firmware version on the Cube.** The VIO checklist was written against PX4 main (v1.17-alpha), but the omni fork is v1.16. `HIL_GPS` decoding and the omni position controller both depend on the version.

---

## 14. Risks and open questions

| # | Item | Owner / next step |
|---|---|---|
| Q1 | **What is `ARM_MAVLINK_URL` on the vehicle** (TELEM1, USB, UDP)? This decides where mavlink-router and wall_hold connect | hardware |
| Q2 | **Arm base → drone body transform** isn't calibrated anywhere yet | measure (CAD + check) |
| Q3 | **Touch vs. 8 mm standoff**: should contact-done mean physically touching? If so: contact offset ≤ 0 with torque limits, and/or a servo-load check | team decision |
| Q4 | **Indoor GNSS fallback**: if VIO quarantines near the wall, PX4 may switch to Here GNSS and jump. Option: disable the fallback for this demo, or have the bridge report its state to wall_hold directly | VIO owner |
| Q5 | **Jetson CPU load**: cuVSLAM, rod_servo (about 30 fps tags + wall fit), H.264 encoding, plus wall_hold (light). Measure with `tools/monitor_jetson.py` | integration |
| Q6 | Arm reaction forces during contact versus omni sideways-force headroom (`OMNI_DFC_MAX_THR 0.20`) | flight test |
| Q7 | Mission start: should wall_hold upload and start the mission, or should the pilot fly MISSION from QGC and wall_hold take over only at the waypoint? (Recommend the latter for the first flights) | team decision |
| Q8 | Firmware version mismatch (§13) | flight-controller owner |

---

## 15. Test plan

```mermaid
flowchart LR
  S1["1 · Offline<br/>wall_hold --self-test<br/>rod_servo --self-test"] --> S2["2 · PX4 Gazebo SITL<br/>6101_gz_hexa_scorpion + wall<br/>synthetic wall/board state"]
  S2 --> S3["3 · Bench, props off<br/>real rod_servo + D435,<br/>move the drone by hand"]
  S3 --> S4["4 · Tethered / low hover<br/>wall hold only,<br/>arm stays home"]
  S4 --> S5["5 · Tethered contact<br/>hold + contact + dwell"]
  S5 --> S6["6 · Full demo<br/>mission → contact → RTL"]
```

| Stage | Setup | Pass criteria |
|---|---|---|
| 1 Offline | Simulated vehicle and wall in `wall_hold --self-test`; existing `rod_servo --self-test` still passes | State machine visits every state; every failsafe path triggers and recovers as in §11 |
| 2 SITL | PX4 SITL (`make px4_sitl gz_hexa_scorpion` with the `6101` airframe), pymavlink on `udp:14540`. A `fake_rod_servo` sends the §9.2 message, computed from the sim's ground-truth pose and the known wall plane, with noise (σ 3 mm, 1°), dropouts and latency (50 ms). Add a random-force / wind plugin to reproduce drift | In HOLD, d stays in 0.40 ± 0.05 m with a ±5 cm disturbance; board kept inside the 50% zone; Offboard loss → Position; RTL completes |
| 3 Bench | Props off, vehicle on a cart in front of the wall board; real `rod_servo` + `wall_hold` with setpoint output **logged, not sent** (`--dry-run`) | Setpoint corrections have the right sign and size when the cart is pushed ±10 cm / ±20 cm sideways; contact-done fires only with a real contact |
| 4 Tethered hold | Safety pilot, tether, arm disabled | 2 min hold: d in band > 95% of the time; no oscillation; pilot takeover works |
| 5 Tethered contact | As 4 + arm | 5/5 contacts confirmed; no arm backouts caused by drone motion |
| 6 Demo | Full mission | Hands-off from mission start to landing |

---

## 16. Work breakdown (if the team decides to go ahead)

| # | Task | Repo | Depends on |
|---|---|---|---|
| W1 | `rod_servo`: `--state-out` fast state message (§9.2) | arm | — |
| W2 | `rod_servo`: `--auto` local command port, stop-wins merge (§9.1) | arm | — |
| W3 | `rod_servo`: FK-verified contact-done (§9.3) + self-test | arm | — |
| W4 | `real/wall_hold.py`: MAVLink layer (heartbeat, modes, mission, setpoints) | arm | — |
| W5 | `real/wall_hold.py`: state machine + control law + failsafes + `--self-test` | arm | W4 |
| W6 | `tools/fake_rod_servo.py` + SITL launch notes (Gazebo wall world) | arm / Flying-Hand-PX4 | W1 format |
| W7 | Arm base → body transform measured into `calibration/` | arm | Q2 |
| W8 | mavlink-router config on the Jetson; `compose.yaml` `wall-hold` service | arm | Q1 |
| W9 | PX4 parameter set for the demo (§13), saved as a params file | Flying-Hand-PX4 | — |
| W10 | Stages 2–6 of §15 | all | W1–W9 |

W1–W3 can be developed and reviewed independently of the flight side; each is a small, self-contained PR with self-tests.

---

## 17. Alternatives considered

| Alternative | Why not (for now) |
|---|---|
| **New PX4 flight mode** (firmware) | Vision runs on the Jetson anyway; firmware iteration is slow; Offboard already reaches the omni controller |
| **ROS 2 external mode** (`px4-ros2-interface-lib`) | Nice QGC integration and failsafes, but needs ROS 2 plus PX4's ROS 2 bridge (uXRCE-DDS) on another port. Neither the arm nor the VIO bridge uses ROS for the FC link |
| **MAVROS** | The `vio-as-gps` stack removed MAVROS; adding ROS just for setpoints adds a large dependency |
| **Velocity setpoints from depth** (no latched position) | Puts depth noise and latency straight into thrust; less stiff during contact |
| **Fuse the wall into PX4's estimator** | Wall-relative position isn't a global measurement; it would conflict with VIO |
| **Run wall_hold inside rod_servo** | Couples flight safety to the arm loop; the repo already separates processes (`arm_guard`) |

---

## 18. Decisions needed from the team

1. Go / no-go on the overall approach (Offboard + separate `wall_hold` process).
2. Q1 (FC port) and Q7 (who starts the mission).
3. Q3: what counts as "contact" for the demo (planned pose vs. physical touch).
4. Q4: GNSS fallback policy near the wall.
5. Owners for W1–W10.
