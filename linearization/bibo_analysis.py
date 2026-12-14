"""BIBO stability of the PID-controlled arm: numbers and figures for the paper.

Linearizes the arm about a target pose q*, closes the loop with the PID (constant gravity torque u0 = g(q*)),
and checks bounded-input bounded-output (BIBO) stability from disturbance torque d to joint deviation dq:

    M ddq + D dq' + dg/dq dq = dtau + d,        dtau = -Kp dq - Kd dq' - Ki integral(dq)

State z = [dq, dq', integral(dq)] (15 states), so   z' = A z + B d,   dq = C z.
The arm is BIBO stable iff every eigenvalue of A has a negative real part, and then
    max|dq_i| <= (sum_j ||g_ij||_1) * max|d|,    g_ij = impulse response from d_j to dq_i.

Run (needs mujoco, numpy, matplotlib):   python linearization/bibo_analysis.py
Writes figures/bibo_poles_freq.pdf, figures/bibo_time.pdf, figures/bibo_scaling.pdf next to this file.
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import pid_demo as P  # noqa: E402
from pid_demo import HOME, JOINTS, N  # noqa: E402

H = 0.002                 # s, simulation step
AMP = 0.2                 # N m, disturbance amplitude used in the time response
SETS = {"tuned": P.load_gains("tuned"),
        "untuned": (20.0, 5.0, 0.05),        # the placeholder gains the tuning is compared with
        "unstable example": (20.0, 3000.0, 0.0)}
OUT = os.path.join(HERE, "figures")
COLORS = plt.get_cmap("tab10").colors


# ------------------------------------------------------------------ linear model
def linearize(model, q):
    """M(q*), dg/dq (q*), D and g(q*) for the five arm joints."""
    data = mujoco.MjData(model)

    def gravity(qq):
        data.qpos[:N], data.qvel[:] = qq, 0
        mujoco.mj_forward(model, data)
        return data.qfrc_bias[:N].copy()

    g0 = gravity(q)
    M = np.zeros((N, N))
    for j in range(N):  # column j of M is M e_j
        unit, column = np.zeros(model.nv), np.zeros(model.nv)
        unit[j] = 1
        mujoco.mj_mulM(model, data, column, unit)
        M[:, j] = column[:N]
    Kg = np.zeros((N, N))
    for j in range(N):  # central differences
        step = np.zeros(N)
        step[j] = 1e-6
        Kg[:, j] = (gravity(q + step) - gravity(q - step)) / 2e-6
    return M, Kg, np.diag(model.dof_damping[:N]), g0


def closed_loop(M, Kg, D, gains):
    """A, B, C of z' = A z + B d, dq = C z, with z = [dq, dq', integral(dq)]."""
    kp, ki, kd = (np.diag(np.broadcast_to(v, N)) for v in gains)
    Z, I, Mi = np.zeros((N, N)), np.eye(N), np.linalg.inv(M)
    A = np.block([[Z, I, Z], [-Mi @ (Kg + kp), -Mi @ (D + kd), -Mi @ ki], [I, Z, Z]])
    return A, np.vstack([Z, Mi, Z]), np.hstack([I, Z, Z])


def is_minimal(A, B, C):
    """PBH test: no eigenvalue of A is uncontrollable or unobservable (poles of A = poles of the transfer matrix)."""
    n = len(A)
    return all(np.linalg.matrix_rank(np.hstack([A - lam * np.eye(n), B]), tol=1e-8) == n
               and np.linalg.matrix_rank(np.vstack([A - lam * np.eye(n), C]), tol=1e-8) == n
               for lam in np.linalg.eigvals(A))


def impulse_response(A, B, C, t):
    """g[i, j, k] = response of dq_i at time t[k] to an impulse in d_j."""
    lam, V = np.linalg.eig(A)
    W, U = C @ V, np.linalg.solve(V, B)
    E = np.exp(np.outer(t, lam))
    return np.array([[(E * (W[i] * U[:, j])).sum(axis=1).real for j in range(N)] for i in range(N)])


def l1_gain(A, B, C):
    """Row sums of the L1 norms of the impulse responses: the BIBO gain from max|d_j| to |dq_i|, and the grid."""
    t = np.arange(0, 20 / np.abs(np.linalg.eigvals(A).real).min(), 5e-4)
    g = impulse_response(A, B, C, t)
    return np.trapezoid(np.abs(g), t, axis=2).sum(axis=1), g, t


def peak_gain(A, B, C):
    """H-infinity norm of G(s) = C (sI - A)^-1 B, and the singular-value curve."""
    w = np.logspace(-2, 3, 800)
    sigma = np.array([np.linalg.svd(C @ np.linalg.solve(1j * x * np.eye(len(A)) - A, B), compute_uv=False)[0]
                      for x in w])
    return w, sigma


# ------------------------------------------------------------------ simulations
def bump(t):
    """Bounded test input, |.| <= 1: a 1 s pulse, then 2 s of a 1.5 Hz sine."""
    if 1.0 <= t < 2.0:
        return 1.0
    return float(np.sin(2 * np.pi * 1.5 * (t - 3.0))) if 3.0 <= t < 5.0 else 0.0


def pulse_sine(amp, T):
    t = np.arange(0, T, H)
    return t, amp * P.DISTURB_SIGN[None, :] * np.array([bump(x) for x in t])[:, None]


def worst_case(g, t, amp, joint):
    """The bounded input that makes |dq_joint| as large as the bound allows: d_j(t) = amp sign(g_ij(T - t))."""
    T = t[-1]
    k = np.arange(0, T, H)
    idx = np.minimum(((T - k) / (t[1] - t[0])).astype(int), len(t) - 1)
    return k, amp * np.sign(g[joint][:, idx]).T


def simulate_linear(A, B, C, d):
    lam, V = np.linalg.eig(A)
    Vi = np.linalg.inv(V)
    Ad = (V * np.exp(lam * H)) @ Vi
    Bd = (V * ((np.exp(lam * H) - 1) / lam)) @ Vi @ B
    z, out = np.zeros(len(A)), np.zeros((len(d), N))
    for k in range(len(d)):
        z = (Ad @ z + Bd @ d[k]).real
        out[k] = C @ z
    return out


def simulate_mujoco(model, q, gains, d):
    """Nonlinear arm held at q* by the PID with constant gravity torque u0 = g(q*), pushed by d(t)."""
    data, pid = mujoco.MjData(model), P.PID(model, *gains)
    data.qpos[:N] = q
    mujoco.mj_forward(model, data)
    u0 = pid.gravity(data.qpos).copy()
    pid.gravity = lambda qpos: u0
    out, peak_torque = np.zeros((len(d), N)), 0.0
    for k in range(len(d)):
        data.ctrl[:N] = pid(data, q)
        data.qfrc_applied[:N] = d[k]
        mujoco.mj_step(model, data)
        out[k] = data.qpos[:N] - q
        peak_torque = max(peak_torque, np.abs(data.ctrl[:N]).max())
    return out, peak_torque


# ------------------------------------------------------------------ figures
def style():
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "mathtext.fontset": "cm",
                         "font.family": "serif", "axes.grid": True, "grid.alpha": 0.25, "lines.linewidth": 1.1})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def figure_poles_freq(sys_):
    fig, (ax_p, ax_f) = plt.subplots(1, 2, figsize=(6.6, 2.7))
    for (name, marker, color) in (("tuned", "x", COLORS[0]), ("untuned", "o", COLORS[1])):
        ev = np.linalg.eigvals(sys_[name]["A"])
        ax_p.plot(ev.real, ev.imag, marker, color=color, mfc="none", ms=5, mew=1.2, ls="", label=name)
        ax_f.loglog(sys_[name]["w"], sys_[name]["sigma"], color=color, label=name)
    ax_p.axvline(0, color="k", lw=0.8)
    ax_p.set_xscale("symlog", linthresh=1)
    ax_p.set_xlim(-250, 1)
    ax_p.set_xticks([-100, -10, -1, 0])
    ax_p.set_xticklabels(["$-100$", "$-10$", "$-1$", "$0$"])
    ax_p.set(xlabel=r"$\mathrm{Re}(\lambda)$ [1/s]", ylabel=r"$\mathrm{Im}(\lambda)$ [1/s]",
             title="(a) closed-loop poles (15 each)")
    ax_p.legend(loc="center left", bbox_to_anchor=(0.0, 0.8))
    ax_f.set(xlabel=r"$\omega$ [rad/s]", ylabel=r"$\bar\sigma(G(j\omega))$ [rad/(N m)]",
             title="(b) disturbance to deviation")
    ax_f.legend(loc="lower left")
    fig.tight_layout()
    save(fig, "bibo_poles_freq")


def figure_time(results):
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.2), sharex=True, gridspec_kw={"height_ratios": [1, 2.2]},
                             constrained_layout=True)
    for col, name in enumerate(("tuned", "untuned")):
        r = results[name]
        t = r["t"]
        for j in range(N):
            axes[0, col].plot(t, r["d"][:, j], color=COLORS[j], lw=0.9)
            axes[1, col].plot(t, np.rad2deg(r["mj"][:, j]), color=COLORS[j], label=JOINTS[j].replace("_", " "))
            axes[1, col].plot(t, np.rad2deg(r["lin"][:, j]), color="k", ls=":", lw=0.9,
                              label="linear model" if j == 0 else None)
        bound = np.rad2deg(r["bound"].max() * AMP)
        for sign in (1, -1):
            axes[1, col].axhline(sign * bound, color="0.4", ls="--", lw=0.9, label="BIBO bound" if sign == 1 else None)
        axes[0, col].set(title=f"{name} gains", ylabel="$d$ [N m]")
        axes[1, col].set(xlabel="time [s]", ylabel=r"deviation $\delta q$ [deg]")
        axes[1, col].set_ylim(-1.45 * bound, 1.45 * bound)
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=7)
    save(fig, "bibo_time")


def figure_summary(sys_, results):
    """One compact figure for the paper (tuned gains only): poles and time response."""
    fig, (ax_p, ax_t) = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw={"width_ratios": [1, 1.5]},
                                     constrained_layout=True)
    r = results["tuned"]
    ev = np.linalg.eigvals(sys_["tuned"]["A"])
    ax_p.plot(ev.real, ev.imag, "x", color=COLORS[0], ms=5, mew=1.2)
    ax_p.axvline(0, color="k", lw=0.8)
    ax_p.set_xscale("symlog", linthresh=1)
    ax_p.set_xlim(-250, 1)
    ax_p.set_xticks([-100, -10, -1, 0])
    ax_p.set_xticklabels(["$-100$", "$-10$", "$-1$", "$0$"])
    ax_p.set(xlabel=r"$\mathrm{Re}(\lambda)$ [1/s]", ylabel=r"$\mathrm{Im}(\lambda)$ [1/s]", title="(a) closed-loop poles")
    for lo, hi in ((1, 2), (3, 5)):
        ax_t.axvspan(lo, hi, color="orange", alpha=0.13, lw=0)
    for j in range(N):
        ax_t.plot(r["t"], np.rad2deg(r["mj"][:, j]), color=COLORS[j], label=JOINTS[j].replace("_", " "))
        ax_t.plot(r["t"], np.rad2deg(r["lin"][:, j]), color="k", ls=":", lw=0.9, label="linear model" if j == 0 else None)
    bound = np.rad2deg(r["bound"].max() * AMP)
    for sign in (1, -1):
        ax_t.axhline(sign * bound, color="0.4", ls="--", lw=0.9, label="BIBO bound" if sign == 1 else None)
    ax_t.set(xlabel="time [s]", ylabel=r"$\delta q$ [deg]", title="(b) response to a bounded disturbance (shaded)")
    ax_t.set_xlim(0, 10)
    ax_t.set_ylim(-1.45 * bound, 1.45 * bound)
    handles, labels = ax_t.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=6.5)
    save(fig, "bibo_summary")


def figure_scaling(results):
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), sharey=False)
    for ax, name in zip(axes, ("tuned", "untuned")):
        s = results[name]["scaling"]
        amps = np.array(s["amps"])
        ax.plot(amps, np.rad2deg(results[name]["bound"].max() * amps), color="0.4", ls="--", label="BIBO bound")
        ax.plot(amps, s["pulse_sine"], "o-", color=COLORS[2], ms=3.5, label="pulse + sine (MuJoCo)")
        ax.plot(s["wc_amps"], s["worst"], "s", color=COLORS[3], ms=4.5, label="worst-case input (MuJoCo)")
        ax.plot(amps, s["worst_lin"], "k.", ms=4, label="worst-case input (linear)")
        ax.set(xlabel=r"disturbance amplitude $\max|d|$ [N m]", ylabel="largest deviation [deg]",
               title=f"({'ab'[name == 'untuned']}) {name} gains")
        ax.legend(loc="upper left")
    fig.tight_layout()
    save(fig, "bibo_scaling")


# ------------------------------------------------------------------ main
def main():
    style()
    model = P.build_model()
    M, Kg, D, g0 = linearize(model, HOME)
    print("at q0: M diag", np.diag(M).round(4), " g(q0)", g0.round(4), " |u0| max", np.abs(g0).max().round(3))
    print("open-loop eigenvalues of A:", np.sort(np.linalg.eigvals(
        np.block([[np.zeros((N, N)), np.eye(N)], [-np.linalg.solve(M, Kg), -np.linalg.solve(M, D)]])).real).round(3))

    sys_, results = {}, {}
    print(f"\n{'gains':<18}{'max Re':>9}{'slowest':>9}{'minimal':>9}{'H-inf':>9}  L1 row sums [rad/(N m)]  -> bound at {AMP} N m [deg]")
    for name, gains in SETS.items():
        A, B, C = closed_loop(M, Kg, D, gains)
        ev = np.linalg.eigvals(A)
        bound, g, tg = l1_gain(A, B, C) if ev.real.max() < 0 else (np.full(N, np.inf), None, None)
        w, sigma = peak_gain(A, B, C)
        sys_[name] = dict(A=A, B=B, C=C, w=w, sigma=sigma, g=g, tg=tg, bound=bound)
        print(f"{name:<18}{ev.real.max():>9.3f}{np.abs(ev.real).min():>9.3f}{str(is_minimal(A, B, C)):>9}"
              f"{sigma.max():>9.4f}  {np.round(bound, 4)}  -> {np.round(np.rad2deg(bound * AMP), 3)}")
    figure_poles_freq(sys_)

    # time response to the pulse + sine, linear model against MuJoCo
    T = 16.0
    t, d = pulse_sine(AMP, T)
    for name in ("tuned", "untuned"):
        s = sys_[name]
        lin = simulate_linear(s["A"], s["B"], s["C"], d)
        mj, torque = simulate_mujoco(model, HOME, SETS[name], d)
        results[name] = dict(t=t, d=d, lin=lin, mj=mj, bound=s["bound"])
        after = t >= 1.0
        print(f"\n{name}: pulse+sine {AMP} N m -> peak dev MuJoCo {np.rad2deg(np.abs(mj[after]).max(axis=0)).round(3)} deg, "
              f"linear {np.rad2deg(np.abs(lin[after]).max(axis=0)).round(3)} deg, "
              f"final MuJoCo {np.rad2deg(mj[-1]).round(3)} deg, peak motor torque {torque:.2f} N m")
    figure_time(results)
    figure_summary(sys_, results)
    if "--quick" in sys.argv:
        return

    # how the largest deviation scales with the amplitude, incl. the worst-case input
    for name in ("tuned", "untuned"):
        s = sys_[name]
        i_star = int(np.argmax(s["bound"]))
        amps = [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
        wc_amps = [0.2, 0.6, 1.0]
        sc = dict(amps=amps, wc_amps=wc_amps, pulse_sine=[], worst=[], worst_lin=[])
        for a in amps:
            _, d = pulse_sine(a, 16.0)
            mj, _ = simulate_mujoco(model, HOME, SETS[name], d)
            sc["pulse_sine"].append(np.rad2deg(np.abs(mj).max()))
            _, dw = worst_case(s["g"], s["tg"], a, i_star)
            sc["worst_lin"].append(np.rad2deg(np.abs(simulate_linear(s["A"], s["B"], s["C"], dw)).max()))
        for a in wc_amps:
            _, dw = worst_case(s["g"], s["tg"], a, i_star)
            mj, _ = simulate_mujoco(model, HOME, SETS[name], dw)
            sc["worst"].append(np.rad2deg(np.abs(mj).max()))
        results[name]["scaling"] = sc
        print(f"\n{name}: worst joint = {JOINTS[i_star]}, bound/N m = {np.rad2deg(s['bound'][i_star]):.3f} deg")
        print("  amps", amps, "\n  pulse+sine MuJoCo", np.round(sc["pulse_sine"], 3), "\n  worst-case linear", np.round(sc["worst_lin"], 3),
              "\n  worst-case MuJoCo", np.round(sc["worst"], 3), "at", wc_amps)
    figure_scaling(results)

    # is it still stable at other poses? (equilibrium u0 = g(q*) each time)
    rng, lo, hi = np.random.default_rng(0), *model.jnt_range[:N].T
    data, rows = mujoco.MjData(model), {k: [] for k in SETS}
    u0max, count = 0.0, 0
    while count < 300:
        q = rng.uniform(lo, hi)
        data.qpos[:N] = q
        mujoco.mj_forward(model, data)
        if data.ncon:
            continue
        count += 1
        Mq, Kq, Dq, gq = linearize(model, q)
        u0max = max(u0max, np.abs(gq).max())
        for name, gains in SETS.items():
            A, B, C = closed_loop(Mq, Kq, Dq, gains)
            ev = np.linalg.eigvals(A)
            rows[name].append((ev.real.max(), l1_gain(A, B, C)[0].max() if ev.real.max() < 0 else np.inf))
    print(f"\n{count} random collision-free poses (largest gravity torque {u0max:.2f} N m):")
    for name, r in rows.items():
        r = np.array(r)
        print(f"  {name:<18} max Re(lambda): worst {r[:, 0].max():.3f}  best {r[:, 0].min():.3f};  "
              f"stable in {np.sum(r[:, 0] < 0)}/{count};  largest L1 gain {np.rad2deg(r[np.isfinite(r[:, 1]), 1].max()):.3f} deg per N m"
              if np.isfinite(r[:, 1]).any() else f"  {name:<18} unstable at all poses")


if __name__ == "__main__":
    main()
