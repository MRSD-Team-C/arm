"""Live web control panel for SO-101 end-effector IK in MuJoCo.

Opens a MuJoCo viewer window plus a local web page with X/Y/Z position and
roll/pitch/yaw orientation sliders. Moving a slider solves IK (via
so101/ik.py) and drives the simulated arm's position actuators in real time.

Requires: pip install mujoco flask

    python -m legacy.web_ik_control
    python -m legacy.web_ik_control --scene inverted   # arm mounted overhead, hanging down
    -> open http://127.0.0.1:5000 in a browser, MuJoCo viewer opens separately

X/Y/Z/orientation sliders are always in the arm's own base frame, so the same
IK solutions apply in either scene -- only the base's placement in the world
differs between "table" and "inverted".

The gripper jaw joint is left untouched by IK; drive it with the extra slider.
"""

import argparse
import os
import threading
import time

import mujoco
import mujoco.viewer
import numpy as np
from flask import Flask, jsonify, request

from so101.ik import Chain, rpy_to_matrix, ik

MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")   # legacy/models: the MuJoCo scenes
SCENES = {
    "table": os.path.join(MODELS, "scene.xml"),
    "inverted": os.path.join(MODELS, "scene_inverted.xml"),
}
HOST, PORT = "127.0.0.1", 5000

chain = Chain()
SHOULDER_PAN_IDX = chain.names.index("shoulder_pan")
SHOULDER_PAN_LOWER = chain.lower[SHOULDER_PAN_IDX]
SHOULDER_PAN_UPPER = chain.upper[SHOULDER_PAN_IDX]

# Compact "folded" reference config for the inverted (ceiling-mounted) scene:
# joint angles that curl the gripper back in almost to the base, found by
# minimizing ||fk(q)|| over shoulder_lift/elbow_flex/wrist_flex (shoulder_pan
# and wrist_roll are pure rolls and don't affect compactness, left at 0) while
# rejecting any configuration where MuJoCo reports self-collision. Holds at
# ~7% of max actuator torque with no self-contact.
FOLDED_POSE = np.array([0.0, np.radians(92.045), np.radians(8.698), np.radians(91.516), 0.0])

LOAD_JOINTS = chain.names + ["gripper"]
WALL_NAMES = ["wall_front", "wall_left", "wall_right", "wall_above", "wall_below"]
WALL_FORCE_SCALE_N = 15.0  # nominal full-scale for the GUI bars only

state_lock = threading.Lock()
state = {
    "target": {"x": 0.20, "y": 0.0, "z": 0.15, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
    "use_orientation": False,
    "q": np.zeros(chain.dof),          # latest IK solution, applied to the sim
    "q_warm": np.zeros(chain.dof),     # warm start for the next solve
    "gripper": 0.0,
    "shoulder_pan_limit": {
        "enabled": False,
        "min_deg": float(np.degrees(SHOULDER_PAN_LOWER)),
        "max_deg": float(np.degrees(SHOULDER_PAN_UPPER)),
    },
    "converged": True,
    "error": 0.0,
    "tip": [0.0, 0.0, 0.0],
    "load": {n: 0.0 for n in LOAD_JOINTS},        # live actuator torque, Nm
    "load_max": {n: 1.0 for n in LOAD_JOINTS},    # actuator forcerange, Nm
    "wall_force": {n: 0.0 for n in WALL_NAMES},   # live contact force magnitude, N
}


def solve_ik(target):
    position = np.array([target["x"], target["y"], target["z"]])
    with state_lock:
        q0 = state["q_warm"]
        limit = state["shoulder_pan_limit"]

    if limit["enabled"]:
        lower = max(SHOULDER_PAN_LOWER, np.radians(limit["min_deg"]))
        upper = min(SHOULDER_PAN_UPPER, np.radians(limit["max_deg"]))
        if lower > upper:
            lower = upper = (lower + upper) / 2.0
    else:
        lower, upper = SHOULDER_PAN_LOWER, SHOULDER_PAN_UPPER

    chain.lower[SHOULDER_PAN_IDX] = lower
    chain.upper[SHOULDER_PAN_IDX] = upper
    try:
        if state["use_orientation"]:
            R = rpy_to_matrix(
                np.radians(target["roll"]),
                np.radians(target["pitch"]),
                np.radians(target["yaw"]),
            )
            q, ok, err = ik(chain, position, target_rotation=R, q0=q0, mode="pose")
        else:
            q, ok, err = ik(chain, position, q0=q0, mode="position")
    finally:
        chain.lower[SHOULDER_PAN_IDX] = SHOULDER_PAN_LOWER
        chain.upper[SHOULDER_PAN_IDX] = SHOULDER_PAN_UPPER

    tip = chain.fk(q)[:3, 3]
    with state_lock:
        state["q"] = q
        state["q_warm"] = q
        state["converged"] = bool(ok)
        state["error"] = float(err)
        state["tip"] = tip.tolist()
    return ok, err, tip


app = Flask(__name__)


@app.post("/api/target")
def api_target():
    body = request.get_json(force=True)
    target = {
        "x": float(body["x"]), "y": float(body["y"]), "z": float(body["z"]),
        "roll": float(body.get("roll", 0.0)),
        "pitch": float(body.get("pitch", 0.0)),
        "yaw": float(body.get("yaw", 0.0)),
    }
    use_orientation = bool(body.get("use_orientation", False))
    with state_lock:
        state["target"] = target
        state["use_orientation"] = use_orientation
        if "gripper" in body:
            state["gripper"] = float(body["gripper"])
        if "shoulder_pan_limit" in body:
            spl = body["shoulder_pan_limit"]
            state["shoulder_pan_limit"] = {
                "enabled": bool(spl.get("enabled", False)),
                "min_deg": float(spl.get("min_deg", state["shoulder_pan_limit"]["min_deg"])),
                "max_deg": float(spl.get("max_deg", state["shoulder_pan_limit"]["max_deg"])),
            }

    ok, err, tip = solve_ik(target)
    return jsonify(
        converged=ok,
        error=err,
        tip=tip.tolist(),
        joints_deg={n: float(np.degrees(v)) for n, v in zip(chain.names, state["q"])},
    )


@app.get("/api/status")
def api_status():
    with state_lock:
        load = dict(state["load"])
        load_max = dict(state["load_max"])
        wall_force = dict(state["wall_force"])
        return jsonify(
            target=state["target"],
            gripper=state["gripper"],
            shoulder_pan_limit=state["shoulder_pan_limit"],
            converged=state["converged"],
            error=state["error"],
            tip=state["tip"],
            joints_deg={n: float(np.degrees(v)) for n, v in zip(chain.names, state["q"])},
            load=load,
            load_max=load_max,
            wall_force=wall_force,
            wall_force_scale=WALL_FORCE_SCALE_N,
        )


@app.get("/")
def index():
    return INDEX_HTML


INDEX_HTML = """
<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>SO-101 IK Control</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 720px; margin: 2rem auto; }
  .row { display: flex; align-items: center; gap: 1rem; margin: 0.6rem 0; }
  .row label { width: 90px; }
  .row input[type=range] { flex: 1; }
  .row output { width: 70px; text-align: right; font-variant-numeric: tabular-nums; }
  #status { margin-top: 1.5rem; padding: 0.8rem; border-radius: 8px; background: #f0f0f0; }
  #status.bad { background: #fde2e2; }
  h1 { font-size: 1.3rem; }
  fieldset { border: 1px solid #ddd; border-radius: 8px; margin-top: 1rem; }
  .load-row { display: flex; align-items: center; gap: 0.6rem; margin: 0.4rem 0; font-size: 0.85rem; }
  .load-row .name { width: 90px; }
  .load-track { flex: 1; height: 14px; background: #eee; border-radius: 4px; overflow: hidden; }
  .load-fill { height: 100%; width: 0%; background: #4caf50; transition: width 0.1s linear, background 0.1s linear; }
  .load-val { width: 90px; text-align: right; font-variant-numeric: tabular-nums; }
</style>
</head>
<body>
<h1>SO-101 end-effector control</h1>

<fieldset>
<legend>Position (m)</legend>
<div class="row"><label for="x">X</label><input id="x" type="range" min="-0.35" max="0.35" step="0.001" value="0.20"><output id="x_out"></output></div>
<div class="row"><label for="y">Y</label><input id="y" type="range" min="-0.35" max="0.35" step="0.001" value="0.00"><output id="y_out"></output></div>
<div class="row"><label for="z">Z</label><input id="z" type="range" min="-0.05" max="0.40" step="0.001" value="0.15"><output id="z_out"></output></div>
</fieldset>

<fieldset>
<legend><label><input id="use_orientation" type="checkbox"> Orientation (deg, best-effort with 5 DOF)</label></legend>
<div class="row"><label for="roll">Roll</label><input id="roll" type="range" min="-180" max="180" step="1" value="0"><output id="roll_out"></output></div>
<div class="row"><label for="pitch">Pitch</label><input id="pitch" type="range" min="-180" max="180" step="1" value="0"><output id="pitch_out"></output></div>
<div class="row"><label for="yaw">Yaw</label><input id="yaw" type="range" min="-180" max="180" step="1" value="0"><output id="yaw_out"></output></div>
</fieldset>

<fieldset>
<legend><label><input id="sp_limit_enabled" type="checkbox"> Restrict shoulder_pan range (deg)</label></legend>
<div class="row"><label for="sp_min">Min</label><input id="sp_min" type="range" min="-110" max="110" step="1" value="-110" disabled><output id="sp_min_out"></output></div>
<div class="row"><label for="sp_max">Max</label><input id="sp_max" type="range" min="-110" max="110" step="1" value="110" disabled><output id="sp_max_out"></output></div>
</fieldset>

<fieldset>
<legend>Gripper</legend>
<div class="row"><label for="gripper">Open/close</label><input id="gripper" type="range" min="-0.17" max="1.74" step="0.01" value="0"><output id="gripper_out"></output></div>
</fieldset>

<div id="status">solving...</div>

<fieldset>
<legend>Servo load (live, % of max torque)</legend>
<div id="load_bars"></div>
</fieldset>

<fieldset>
<legend>Wall contact force (live, N)</legend>
<div id="wall_bars"></div>
</fieldset>

<script>
const LOAD_JOINTS = ["shoulder_pan","shoulder_lift","elbow_flex","wrist_flex","wrist_roll","gripper"];
const WALL_NAMES = ["wall_front","wall_left","wall_right","wall_above","wall_below"];
const loadBars = document.getElementById("load_bars");
for (const name of LOAD_JOINTS) {
  const row = document.createElement("div");
  row.className = "load-row";
  row.innerHTML = `<div class="name">${name}</div><div class="load-track"><div class="load-fill" id="load_${name}"></div></div><div class="load-val" id="loadval_${name}">0%</div>`;
  loadBars.appendChild(row);
}
const wallBars = document.getElementById("wall_bars");
for (const name of WALL_NAMES) {
  const row = document.createElement("div");
  row.className = "load-row";
  row.innerHTML = `<div class="name">${name}</div><div class="load-track"><div class="load-fill" id="wall_${name}"></div></div><div class="load-val" id="wallval_${name}">0 N</div>`;
  wallBars.appendChild(row);
}

function pollLoad() {
  fetch("/api/status").then(r => r.json()).then(data => {
    for (const name of LOAD_JOINTS) {
      const torque = data.load[name] ?? 0;
      const max = data.load_max[name] || 1;
      const pct = Math.min(100, Math.abs(torque) / max * 100);
      const fill = document.getElementById("load_" + name);
      const val = document.getElementById("loadval_" + name);
      fill.style.width = pct.toFixed(1) + "%";
      fill.style.background = pct > 85 ? "#e53935" : pct > 60 ? "#fb8c00" : "#4caf50";
      val.textContent = `${torque.toFixed(2)} Nm (${pct.toFixed(0)}%)`;
    }
    const scale = data.wall_force_scale || 15.0;
    for (const name of WALL_NAMES) {
      const force = data.wall_force[name] ?? 0;
      const pct = Math.min(100, force / scale * 100);
      const fill = document.getElementById("wall_" + name);
      const val = document.getElementById("wallval_" + name);
      fill.style.width = pct.toFixed(1) + "%";
      fill.style.background = pct > 85 ? "#e53935" : pct > 60 ? "#fb8c00" : "#4caf50";
      val.textContent = `${force.toFixed(2)} N`;
    }
  }).finally(() => setTimeout(pollLoad, 200));
}
pollLoad();
</script>

<script>
const ids = ["x","y","z","roll","pitch","yaw","gripper","sp_min","sp_max"];
const out = id => document.getElementById(id + "_out");
const el = id => document.getElementById(id);

function currentPayload() {
  return {
    x: parseFloat(el("x").value), y: parseFloat(el("y").value), z: parseFloat(el("z").value),
    roll: parseFloat(el("roll").value), pitch: parseFloat(el("pitch").value), yaw: parseFloat(el("yaw").value),
    gripper: parseFloat(el("gripper").value),
    use_orientation: el("use_orientation").checked,
    shoulder_pan_limit: {
      enabled: el("sp_limit_enabled").checked,
      min_deg: parseFloat(el("sp_min").value),
      max_deg: parseFloat(el("sp_max").value),
    },
  };
}

let pending = false, dirty = false;
function send() {
  if (pending) { dirty = true; return; }
  pending = true;
  fetch("/api/target", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(currentPayload()),
  }).then(r => r.json()).then(data => {
    const status = document.getElementById("status");
    const joints = Object.entries(data.joints_deg).map(([k,v]) => `${k}: ${v.toFixed(1)}°`).join(", ");
    status.className = data.converged ? "" : "bad";
    status.innerHTML = `<b>${data.converged ? "converged" : "NOT converged"}</b> ` +
      `(error ${data.error.toFixed(4)} m)<br>tip: [${data.tip.map(v=>v.toFixed(3)).join(", ")}]<br>${joints}`;
  }).finally(() => {
    pending = false;
    if (dirty) { dirty = false; send(); }
  });
}

for (const id of ids) {
  el(id).addEventListener("input", () => { out(id).textContent = el(id).value; send(); });
}

el("sp_limit_enabled").addEventListener("change", () => {
  const enabled = el("sp_limit_enabled").checked;
  el("sp_min").disabled = !enabled;
  el("sp_max").disabled = !enabled;
  send();
});

// Sync sliders from the server's current state (e.g. a folded starting pose)
// instead of blindly pushing this page's hardcoded slider defaults on load.
fetch("/api/status").then(r => r.json()).then(data => {
  el("x").value = data.target.x; el("y").value = data.target.y; el("z").value = data.target.z;
  el("roll").value = data.target.roll; el("pitch").value = data.target.pitch; el("yaw").value = data.target.yaw;
  el("gripper").value = data.gripper;
  el("sp_limit_enabled").checked = data.shoulder_pan_limit.enabled;
  el("sp_min").value = data.shoulder_pan_limit.min_deg;
  el("sp_max").value = data.shoulder_pan_limit.max_deg;
  el("sp_min").disabled = el("sp_max").disabled = !data.shoulder_pan_limit.enabled;
  for (const id of ids) out(id).textContent = el(id).value;

  const status = document.getElementById("status");
  const joints = Object.entries(data.joints_deg).map(([k,v]) => `${k}: ${v.toFixed(1)}°`).join(", ");
  status.className = data.converged ? "" : "bad";
  status.innerHTML = `<b>${data.converged ? "converged" : "NOT converged"}</b> ` +
    `(error ${data.error.toFixed(4)} m)<br>tip: [${data.tip.map(v=>v.toFixed(3)).join(", ")}]<br>${joints}`;
});
</script>
</body>
</html>
"""


def run_sim(model_path, initial_q=None):
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)

    actuator_ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in chain.names
    ]
    gripper_actuator = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper")
    all_actuator_ids = actuator_ids + [gripper_actuator]

    wall_gids = {}
    for name in WALL_NAMES:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if gid != -1:
            wall_gids[gid] = name

    with state_lock:
        state["load_max"] = {
            n: float(max(abs(model.actuator_forcerange[aid, 0]), abs(model.actuator_forcerange[aid, 1])))
            for n, aid in zip(LOAD_JOINTS, all_actuator_ids)
        }

    if initial_q is not None:
        # Set qpos directly too, so the arm starts folded instead of snapping
        # there from qpos=0 once the position actuators kick in.
        for name, angle in zip(chain.names, initial_q):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            data.qpos[model.jnt_qposadr[jid]] = angle
        mujoco.mj_forward(model, data)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            step_start = time.time()
            with state_lock:
                q = state["q"]
                grip = state["gripper"]
            for aid, val in zip(actuator_ids, q):
                data.ctrl[aid] = val
            data.ctrl[gripper_actuator] = grip

            mujoco.mj_step(model, data)
            viewer.sync()

            wall_force = {n: 0.0 for n in WALL_NAMES}
            force6 = np.zeros(6)
            for i in range(data.ncon):
                c = data.contact[i]
                name = wall_gids.get(c.geom1) or wall_gids.get(c.geom2)
                if name is None:
                    continue
                mujoco.mj_contactForce(model, data, i, force6)
                wall_force[name] += float(np.linalg.norm(force6[:3]))

            with state_lock:
                state["load"] = {
                    n: float(data.actuator_force[aid]) for n, aid in zip(LOAD_JOINTS, all_actuator_ids)
                }
                state["wall_force"] = wall_force

            dt = model.opt.timestep - (time.time() - step_start)
            if dt > 0:
                time.sleep(dt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", choices=sorted(SCENES), default="table",
                         help="table = base sitting on the table (default); "
                              "inverted = base mounted overhead, arm hanging down")
    args = parser.parse_args()

    initial_q = None
    if args.scene == "inverted":
        initial_q = FOLDED_POSE.copy()
        tip = chain.fk(initial_q)[:3, 3]
        with state_lock:
            state["q"] = initial_q.copy()
            state["q_warm"] = initial_q.copy()
            state["tip"] = tip.tolist()
            state["target"] = {
                "x": float(tip[0]), "y": float(tip[1]), "z": float(tip[2]),
                "roll": 0.0, "pitch": 0.0, "yaw": 0.0,
            }

    server_thread = threading.Thread(
        target=lambda: app.run(host=HOST, port=PORT, debug=False, use_reloader=False),
        daemon=True,
    )
    server_thread.start()
    print("scene         : %s" % args.scene)
    print("control panel : http://%s:%d" % (HOST, PORT))
    run_sim(SCENES[args.scene], initial_q=initial_q)


if __name__ == "__main__":
    main()
