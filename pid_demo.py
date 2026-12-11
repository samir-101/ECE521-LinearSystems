"""PID position control of the 5-DOF arm in MuJoCo.

Moves the arm from a start pose to a goal pose with one PID per joint plus gravity compensation:

    tau = g(q) + Kp e + Ki * integral(e) - Kd qdot,     e = q_goal - q

Two gain sets: --mode untuned (default, deliberately oscillatory) or --mode tuned (per-joint gains from
pid_gains.xml, made by pid_rls_tuning.py). Run in the roboArm conda env:

    python pid_demo.py                                              # default: large move, see DEFAULT_START/GOAL
    python pid_demo.py --start 0 0 -17 -17 0 --goal 60 -30 -40 20 0  # joint angles [deg]
    python pid_demo.py --xyz --start 0.2 -0.15 0.55 --goal 0.1 0.0 0.6  # gripper position [m], world frame
    python pid_demo.py --mode tuned                                  # tuned gains + disturbance test (BIBO demo)
    python pid_demo.py --mode tuned --disturb 0.5                    # larger bounded disturbance [N m]
    python pid_demo.py --mode tuned --disturb 0                      # no disturbance
    python pid_demo.py ... --kp 40 --ki 10 --kd 1                    # override the gains of the chosen mode

Joint order: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll.
A bounded torque disturbance (a pulse, then a sine) is applied to every joint after the arm has settled, to
show BIBO stability: bounded input -> bounded (small) deviation. A plot is saved to pid_disturbance_<mode>.png.
The theory is written up in BIBO_stability.md.
In the viewer, press R to replay. Close the window to quit.
"""

import argparse
import os
import time
import xml.etree.ElementTree as ET

import mujoco
import mujoco.viewer
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCENE = os.path.join(HERE, "sim-engine", "assets", "so101_scene.xml")
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
N = len(JOINTS)
HOME = np.array([0.0, 0.0, -0.3, -0.3, 0.0])  # rad, the pose the model was linearized at

GAINS_FILE = os.path.join(HERE, "pid_gains.xml")
UNTUNED = (20.0, 3000.0, 0.0)  # (Kp, Ki, Kd) deliberately oscillatory: huge Ki, no damping term, same for every joint
KP, KI, KD = UNTUNED            # kept for pid_rls_tuning.py, which compares against these gains
DEFAULT_START = [-90.0, -60.0, -20.0, -60.0, -90.0]  # deg, used when --start is not given
DEFAULT_GOAL = [90.0, 30.0, -120.0, 60.0, 90.0]       # deg, used when --goal is not given (big move from start)
TORQUE_LIMIT = 3.35          # N m, STS3215 servo limit from the official SO-101 model
HOLD_TIME = 1.0              # s, hold the start pose before stepping the reference to the goal

# Bounded disturbance torque d(t) = DISTURB_SIGN * amp * shape(t), |d| <= amp, applied to every joint.
# Times are seconds after the move starts (the arm has settled by then).
DISTURB_AMP = 0.2                                      # N m, default peak amplitude (same as the tuning load)
DISTURB_SIGN = np.array([1.0, -1.0, 1.0, -1.0, 1.0])   # alternate directions so the joints do not all push one way
PULSE = (3.0, 4.0)                                     # constant torque in this window
SINE = (5.0, 7.0)                                      # sinusoidal torque in this window
SINE_HZ = 1.5
RUN_TIME, RUN_TIME_DISTURBED = 5.0, 9.0                # s after the move starts


def build_model():
    """Load the simulator scene with torque motors on the arm and no loose objects."""
    root = ET.parse(SCENE).getroot()
    world = root.find("worldbody")
    for name in ("box", "bowl"):
        world.remove(world.find(f"body[@name='{name}']"))

    # The arm can hit the table and floor, but ignores its own (overlapping) links.
    base = world.find("body[@name='base_link']")
    for geom in base.iter("geom"):
        geom.set("contype", "2")
        geom.set("conaffinity", "1")
    base.find("geom").attrib.update(contype="0", conaffinity="0")  # base is bolted to the table

    actuators = root.find("actuator")
    for act in list(actuators):
        if act.get("joint") in JOINTS:  # position servo -> torque motor (fingers keep their servos)
            actuators.remove(act)
    for i, name in enumerate(JOINTS):
        actuators.insert(i, ET.Element("motor", name=name, joint=name, gear="1",
                                       ctrlrange=f"{-TORQUE_LIMIT} {TORQUE_LIMIT}"))
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def load_gains(mode):
    """(Kp, Ki, Kd) for the chosen mode; each is a scalar (untuned) or one value per joint (tuned)."""
    if mode == "untuned":
        return UNTUNED
    joints = {j.get("name"): j for j in ET.parse(GAINS_FILE).getroot().findall("joint")}
    return tuple(np.array([float(joints[name].get(key)) for name in JOINTS]) for key in ("kp", "ki", "kd"))


def disturbance_shape(t):
    """Bounded signal with |s| <= 1; t = seconds since the move started."""
    if PULSE[0] <= t < PULSE[1]:
        return 1.0
    if SINE[0] <= t < SINE[1]:
        return float(np.sin(2 * np.pi * SINE_HZ * (t - SINE[0])))
    return 0.0


class PID:
    """Independent PID per joint, gravity compensation, torque limit and anti-windup."""

    def __init__(self, model, kp, ki, kd):
        self.model, self.kp, self.ki, self.kd = model, kp, ki, kd
        self.scratch = mujoco.MjData(model)  # used only to evaluate g(q)
        self.reset()

    def reset(self):
        self.integral = np.zeros(N)

    def gravity(self, qpos):
        self.scratch.qpos[:] = qpos
        self.scratch.qvel[:] = 0  # no Coriolis terms, so qfrc_bias is g(q)
        mujoco.mj_forward(self.model, self.scratch)
        return self.scratch.qfrc_bias[:N]

    def __call__(self, data, q_ref):
        error = q_ref - data.qpos[:N]
        new_integral = self.integral + error * self.model.opt.timestep
        tau = self.gravity(data.qpos) + self.kp * error + self.ki * new_integral - self.kd * data.qvel[:N]
        # Anti-windup: stop integrating a joint while its motor is saturated.
        self.integral = np.where(np.abs(tau) < TORQUE_LIMIT, new_integral, self.integral)
        return np.clip(tau, -TORQUE_LIMIT, TORQUE_LIMIT)


class Simulation:
    def __init__(self, model, pid, q_start, q_goal, amp=0.0):
        self.model, self.pid, self.q_start, self.q_goal, self.amp = model, pid, q_start, q_goal, amp
        self.end_time = HOLD_TIME + (RUN_TIME_DISTURBED if amp > 0 else RUN_TIME)
        self.data = mujoco.MjData(model)
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:N] = self.q_start
        mujoco.mj_forward(self.model, self.data)
        self.pid.reset()
        self.t, self.q, self.d, self.hit = [], [], [], False

    def step(self):
        ref = self.q_start if self.data.time < HOLD_TIME else self.q_goal
        self.data.ctrl[:N] = self.pid(self.data, ref)
        d = self.amp * DISTURB_SIGN * disturbance_shape(self.data.time - HOLD_TIME)
        self.data.qfrc_applied[:N] = d  # external torque the controller knows nothing about
        mujoco.mj_step(self.model, self.data)
        self.hit |= self.data.ncon > 0
        self.t.append(self.data.time)
        self.q.append(self.data.qpos[:N].copy())
        self.d.append(d)

    def disturbed(self):
        return self.amp > 0 and disturbance_shape(self.data.time - HOLD_TIME) != 0.0

    def report(self):
        t, q = np.array(self.t) - HOLD_TIME, np.rad2deg(self.q)
        goal, start = np.rad2deg(self.q_goal), np.rad2deg(self.q_start)
        after = t >= 0
        t, q = t[after], q[after]
        print(f"\n{'joint':<15}{'start':>8}{'goal':>8}{'final':>8}{'error':>8}{'overshoot':>11}{'settling':>10}")
        for j, name in enumerate(JOINTS):
            overshoot = max(0.0, (np.sign(goal[j] - start[j]) * (q[:, j] - goal[j])).max())
            outside = np.flatnonzero(np.abs(q[:, j] - goal[j]) > 1.0)
            if len(outside) == 0:
                settle = "0.00 s"
            else:
                settle = "never" if outside[-1] == len(t) - 1 else f"{t[outside[-1] + 1]:.2f} s"
            print(f"{name:<15}{start[j]:>8.1f}{goal[j]:>8.1f}{q[-1, j]:>8.1f}{goal[j] - q[-1, j]:>8.2f}"
                  f"{overshoot:>11.2f}{settle:>10}")
        print("All angles in degrees. Settling = time to stay within 1 degree of the goal.")
        if self.hit:
            print("WARNING: the arm hit the table or floor during the motion.")
        if self.amp > 0:
            self.report_disturbance()

    def report_disturbance(self):
        info = bibo_analysis(self.model, self.q_goal, self.pid.kp, self.pid.ki, self.pid.kd)
        t = np.array(self.t) - HOLD_TIME
        dev = np.rad2deg(np.array(self.q) - self.q_goal)
        window = t >= PULSE[0]
        print(f"\nDisturbance: at most {self.amp} N m on every joint (pulse {PULSE[0]:.0f}-{PULSE[1]:.0f} s, "
              f"{SINE_HZ} Hz sine {SINE[0]:.0f}-{SINE[1]:.0f} s)")
        print(f"{'joint':<15}{'peak dev':>10}{'final dev':>11}{'BIBO bound':>12}{'stable':>8}")
        for j, name in enumerate(JOINTS):
            bound = np.rad2deg(info[j]["l1"] * self.amp)
            print(f"{name:<15}{np.abs(dev[window, j]).max():>9.2f}°{dev[-1, j]:>10.2f}°"
                  f"{bound:>11.2f}°{'yes' if info[j]['stable'] else 'NO':>8}")
        print("BIBO bound = amp * L1 norm of the disturbance-to-deviation impulse response (see BIBO_stability.md).")
        plot_results(self, info)


def bibo_analysis(model, q, kp, ki, kd):
    """Per-joint BIBO analysis of the closed loop, treating each joint as J x'' + b x' = u + d around pose q.

    With the PID law the deviation x = q - q_goal obeys  X(s)/D(s) = s / (J s^3 + (b+Kd) s^2 + Kp s + Ki).
    Returns, per joint: poles, stable (all poles in the open left half plane) and l1 = integral |g(t)| dt,
    the gain from max|d| to max|x| (infinite when unstable).
    """
    data = mujoco.MjData(model)
    data.qpos[:N] = q
    mujoco.mj_forward(model, data)
    mass_diag = np.zeros(N)  # M[j, j] via M @ e_j, which works in every MuJoCo version
    for j in range(N):
        unit, column = np.zeros(model.nv), np.zeros(model.nv)
        unit[j] = 1.0
        mujoco.mj_mulM(model, data, column, unit)
        mass_diag[j] = column[j]
    kp, ki, kd = (np.broadcast_to(v, N) for v in (kp, ki, kd))
    out = []
    for j in range(N):
        inertia, damping = mass_diag[j], model.dof_damping[j]
        den = np.array([inertia, damping + kd[j], kp[j], ki[j]])
        poles = np.roots(den)
        stable = bool(np.all(poles.real < 0))
        routh = (damping + kd[j]) * kp[j] > inertia * ki[j]  # Routh-Hurwitz for a cubic with positive coefficients
        l1 = np.inf
        if stable:
            residue = poles / (3 * den[0] * poles ** 2 + 2 * den[1] * poles + den[2])  # N(p)/D'(p), N(s)=s
            time = np.linspace(0, 20 / np.abs(poles.real).min(), 200001)
            g = (residue[:, None] * np.exp(np.outer(poles, time))).sum(axis=0).real
            l1 = np.trapezoid(np.abs(g), time)
        out.append(dict(poles=poles, stable=stable, routh=routh, l1=l1, inertia=inertia, damping=damping))
    return out


def plot_results(sim, info, path=None):
    """Save the disturbance input, the deviation it causes, and the closed-loop poles to a PNG."""
    try:
        import matplotlib
        matplotlib.use("Agg")  # file output only, never fights with the MuJoCo window
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed (pip install matplotlib): skipping the plot.")
        return
    path = path or os.path.join(HERE, f"pid_disturbance_{sim.mode}.png")
    t = np.array(sim.t) - HOLD_TIME
    dev = np.rad2deg(np.array(sim.q) - sim.q_goal)
    d = np.array(sim.d)
    show = t >= 2.0  # the big move is over; zoom in on the deviation
    fig = plt.figure(figsize=(11, 8), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, width_ratios=[2.2, 1])
    ax_d, ax_x, ax_p = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[:, 1])
    colors = plt.get_cmap("tab10").colors
    for j, name in enumerate(JOINTS):
        ax_d.plot(t[show], d[show, j], color=colors[j], lw=1, label=name)
        ax_x.plot(t[show], dev[show, j], color=colors[j], lw=1.4, label=name)
        bound = np.rad2deg(info[j]["l1"] * sim.amp)
        if np.isfinite(bound):
            ax_x.axhline(bound, color=colors[j], ls=":", lw=0.8)
            ax_x.axhline(-bound, color=colors[j], ls=":", lw=0.8)
        ax_p.plot(info[j]["poles"].real, info[j]["poles"].imag, "x", color=colors[j], ms=9, mew=2, label=name)
    for ax in (ax_d, ax_x):
        for lo, hi in (PULSE, SINE):
            ax.axvspan(lo, hi, color="orange", alpha=0.12)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel("time since the move started [s]")
    ax_d.set(ylabel="disturbance torque d(t) [N m]", title="Bounded input: |d| <= %.2f N m (shaded = disturbed)" % sim.amp)
    ax_x.set(ylabel="deviation from goal [deg]", title="Output: joint deviation (dotted = theoretical BIBO bound)")
    ax_d.set_ylim(-1.5 * sim.amp, 1.5 * sim.amp)
    ax_d.legend(ncol=5, fontsize=8, loc="upper right")
    ax_p.axvline(0, color="k", lw=0.8)
    ax_p.set(xlabel="Re(s) [1/s]", ylabel="Im(s) [1/s]", title=f"Closed-loop poles ({sim.mode})")
    ax_p.set_xscale("symlog", linthresh=1)
    ax_p.set_ylim(-5, 5)
    ax_p.legend(fontsize=8)
    ax_p.grid(alpha=0.3)
    fig.suptitle(f"BIBO stability demo, {sim.mode} PID gains", fontsize=13)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"Plot saved to {path}")


def solve_ik(model, xyz):
    """Joint angles that put the gripper at xyz (damped least squares, several starting guesses)."""
    data, site = mujoco.MjData(model), model.site("ee_site").id
    lo, hi = model.jnt_range[:N].T
    rng = np.random.default_rng(0)
    for guess in [HOME] + list(rng.uniform(np.maximum(lo, -1.5), np.minimum(hi, 1.5), (30, N))):
        data.qpos[:N] = guess
        data.qpos[4] = 0  # keep the wrist level
        for _ in range(300):
            mujoco.mj_forward(model, data)
            error = xyz - data.site_xpos[site]
            if np.linalg.norm(error) < 1e-4:
                if data.ncon == 0:
                    return data.qpos[:N].copy()
                break
            jac = np.zeros((3, model.nv))
            mujoco.mj_jacSite(model, data, jac, None, site)
            J = jac[:, :4]
            dq = J.T @ np.linalg.solve(J @ J.T + 0.02 ** 2 * np.eye(3), error)
            data.qpos[:4] = np.clip(data.qpos[:4] + 0.5 * dq, lo[:4], hi[:4])
    raise ValueError(f"position {xyz} m is out of reach or touches the table")


def parse_pose(model, label, values, use_xyz):
    """Turn user input into valid joint angles in radians."""
    count = 3 if use_xyz else N
    if len(values) != count or not np.all(np.isfinite(values)):
        raise ValueError(f"{label}: expected {count} numbers, got {values}")
    if use_xyz:
        return solve_ik(model, np.array(values))
    q = np.deg2rad(values)
    for j, name in enumerate(JOINTS):
        lo, hi = np.rad2deg(model.jnt_range[j])
        if not lo - 0.01 <= values[j] <= hi + 0.01:
            raise ValueError(f"{label}: {name} = {values[j]} deg is outside [{lo:.0f}, {hi:.0f}]")
    data = mujoco.MjData(model)
    data.qpos[:N] = q
    mujoco.mj_forward(model, data)
    if data.ncon > 0:
        raise ValueError(f"{label}: this pose touches the table or floor")
    return q


def run_viewer(sim, q_goal):
    ghost = mujoco.MjData(sim.model)  # only used to find where the gripper should end up
    ghost.qpos[:N] = q_goal
    mujoco.mj_forward(sim.model, ghost)
    target = ghost.site("ee_site").xpos.copy()

    replay = [False]

    def on_key(key):
        if key == ord("R"):
            replay[0] = True

    with mujoco.viewer.launch_passive(sim.model, sim.data, key_callback=on_key) as viewer:
        viewer.cam.lookat[:] = [0, -0.1, 0.5]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.1, 120, -20
        with viewer.lock():  # green sphere at the goal
            mujoco.mjv_initGeom(viewer.user_scn.geoms[0], mujoco.mjtGeom.mjGEOM_SPHERE, [0.012, 0, 0],
                                target, np.eye(3).ravel(), np.array([0.1, 0.9, 0.2, 0.6], dtype=np.float32))
            viewer.user_scn.ngeom = 1
        clock, reported = time.time(), False
        while viewer.is_running():
            if replay[0]:
                replay[0] = False
                with viewer.lock():
                    sim.reset()
                clock, reported = time.time(), False
            with viewer.lock():
                deadline = time.time() + 0.02  # never block the window if the computer falls behind
                while sim.data.time < time.time() - clock and time.time() < deadline:
                    sim.step()
            viewer.user_scn.geoms[0].rgba[:] = [0.9, 0.1, 0.1, 0.6] if sim.disturbed() else [0.1, 0.9, 0.2, 0.6]
            if not reported and sim.data.time > sim.end_time:
                sim.report()
                print("Press R in the viewer to replay, or close the window to quit.")
                reported = True
            viewer.sync()
            time.sleep(1 / 120)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", type=float, nargs="+", help="start pose (5 joint angles in deg, or x y z with --xyz)")
    parser.add_argument("--goal", type=float, nargs="+", help="goal pose, same format")
    parser.add_argument("--xyz", action="store_true", help="poses are gripper positions in metres")
    parser.add_argument("--mode", choices=["untuned", "tuned"], default="untuned",
                        help="gain set: untuned (oscillates) or tuned (from pid_gains.xml)")
    parser.add_argument("--disturb", type=float, default=DISTURB_AMP,
                        help="peak amplitude [N m] of the bounded disturbance on every joint (0 = none)")
    parser.add_argument("--kp", type=float, help="override Kp of the chosen mode (all joints)")
    parser.add_argument("--ki", type=float, help="override Ki of the chosen mode (all joints)")
    parser.add_argument("--kd", type=float, help="override Kd of the chosen mode (all joints)")
    parser.add_argument("--headless", action="store_true", help="simulate 5 s without a window and print the results")
    args = parser.parse_args()

    model = build_model()
    try:
        q_start = parse_pose(model, "Start", args.start or DEFAULT_START, args.xyz and bool(args.start))
        q_goal = parse_pose(model, "Goal", args.goal or DEFAULT_GOAL, args.xyz and bool(args.goal))
    except ValueError as err:
        parser.error(str(err))

    print("start [deg]:", np.rad2deg(q_start).round(1), "  goal [deg]:", np.rad2deg(q_goal).round(1))
    kp, ki, kd = (default if given is None else given
                  for default, given in zip(load_gains(args.mode), (args.kp, args.ki, args.kd)))
    print(f"mode: {args.mode}")
    print(f"gains: Kp={np.round(kp, 2)}  Ki={np.round(ki, 2)}  Kd={np.round(kd, 3)}")
    sim = Simulation(model, PID(model, kp, ki, kd), q_start, q_goal, args.disturb)
    sim.mode = args.mode
    if args.headless:
        while sim.data.time < sim.end_time:
            sim.step()
        sim.report()
    else:
        run_viewer(sim, q_goal)


if __name__ == "__main__":
    main()
