# BIBO stability of the PID-controlled arm

This note explains, in full, how `pid_demo.py` shows that the tuned PID is BIBO stable: a small, bounded
disturbance torque produces only a small, bounded deviation of the arm, and the arm returns to the goal.
It covers the theory, the numbers for this arm, and how each step is implemented in the code.

Contents: 1. Definition, 2. Model, 3. Control law and error dynamics, 4. Transfer function,
5. Stability test (Routh-Hurwitz), 6. BIBO theorem and the bound, 7. Results, 8. Why untuned fails,
9. Assumptions and limits, 10. Implementation, 11. How to reproduce.

---

## 1. Definition

A system is **bounded-input bounded-output (BIBO) stable** if every bounded input produces a bounded output:

    |u(t)| <= M_u for all t   ==>   |y(t)| <= M_y for all t   (M_y finite, starting from rest).

Here:

- **input** u = d(t), an external torque on a joint that the controller knows nothing about
  (a payload, a bump, a person pushing the arm). It is bounded: |d(t)| <= d_max.
- **output** y = x(t) = q(t) - q_goal, how far the joint is from where it should be.

"A little bit of perturbation is allowed and the arm compensates with a little deviation" is exactly this
statement, with a quantitative promise: **max|x| <= K * d_max** for a fixed gain K that depends only on the
controller and the arm (Section 6).

## 2. Model of one joint

The simulation is a full nonlinear 5-DOF arm, but near a pose each joint behaves like a mass with damping.
For joint j, with the other joints held by their own controllers:

    J x'' + b x' = u + d

| symbol | meaning | value in this project |
|---|---|---|
| J | effective inertia of the joint, M[j,j] of the mass matrix (includes rotor armature) | 0.020 - 0.030 kg m^2 (read from MuJoCo at the goal pose) |
| b | joint viscous damping | 1.5 N m s/rad (set in `so101_scene.xml`) |
| u | motor torque from the controller | limited to +-3.35 N m |
| d | external disturbance torque | bounded, |d| <= d_max |

Gravity is cancelled by the controller's feed-forward term g(q) (Section 3), so it does not appear. The torque
from the other joints (inertial coupling, Coriolis) is treated as small and is checked by simulation (Section 9).

## 3. Control law and error dynamics

`PID.__call__` computes

    u = g(q) + Kp e + Ki * integral(e) - Kd q',        e = q_goal - q.

The derivative acts on the measurement q' (not on e'), so a step in the goal does not cause a torque spike.
With x = q - q_goal and a constant goal, e = -x and q' = x'. Substituting into the joint model (the g(q) term
cancels gravity):

    J x'' + b x' = -Kp x - Ki * integral(x) - Kd x' + d

    J x'' + (b + Kd) x' + Kp x + Ki * integral(x) = d.                              (1)

Equation (1) is a linear ODE driven only by d. The goal does not appear: stability does not depend on where the
arm is going.

## 4. Transfer function

Take the Laplace transform of (1) with zero initial conditions (X(s), D(s)); integral(x) becomes X/s:

    (J s^2 + (b + Kd) s + Kp + Ki/s) X = D

    G(s) = X(s) / D(s) = s / ( J s^3 + (b + Kd) s^2 + Kp s + Ki ).                  (2)

The denominator is the **characteristic polynomial**

    p(s) = a3 s^3 + a2 s^2 + a1 s + a0,   a3 = J,  a2 = b + Kd,  a1 = Kp,  a0 = Ki.

The closed-loop **poles** are the roots of p(s). Note the numerator: G(0) = 0. This is the integral action; see
Section 6 (constant disturbances are rejected completely).

## 5. Stability test: Routh-Hurwitz

For a cubic with positive coefficients, all roots have negative real parts if and only if

    a2 * a1 > a3 * a0     i.e.     (b + Kd) * Kp  >  J * Ki.                         (3)

(Routh array: row s^3 = [a3, a1], row s^2 = [a2, a0], row s^1 first entry = (a2 a1 - a3 a0)/a2, row s^0 = a0.
No sign change in the first column <=> a2 a1 > a3 a0 with all a_i > 0.)

Intuition for (3): the integrator adds phase lag, the damping b + Kd and the proportional gain pull it back.
Too much Ki relative to damping and Kp makes the loop oscillate with growing amplitude.

### Tuned gains (`--mode tuned`, from `pid_gains.xml`)

| joint | Kp | Ki | Kd | (b+Kd) Kp | J Ki | (3) holds | closed-loop poles [1/s] |
|---|---|---|---|---|---|---|---|
| shoulder_pan | 140.7 | 452.3 | 2.81 | 607 | 12.5 | yes | -111.4, -40.7, -3.6 |
| shoulder_lift | 145.3 | 467.2 | 2.96 | 648 | 14.0 | yes | -103.5, -41.9, -3.6 |
| elbow_flex | 97.2 | 312.6 | 1.48 | 290 | 7.4 | yes | -69.7, -52.6, -3.6 |
| wrist_flex | 81.8 | 263.0 | 1.01 | 205 | 5.3 | yes | -63.1, -57.2, -3.6 |
| wrist_roll | 80.9 | 260.1 | 0.98 | 201 | 5.2 | yes | -60.4, -59.6, -3.6 |

All poles are real and negative, so every joint is asymptotically stable. The slowest pole (-3.6 1/s, time
constant about 0.28 s) is the integral action; it sets how fast a held disturbance is removed.

## 6. BIBO theorem and the bound

**Theorem.** For a linear time-invariant system with a rational transfer function G(s), the following are
equivalent:

1. every pole of G(s) has negative real part;
2. the impulse response g(t) is absolutely integrable, ||g||_1 = integral_0^inf |g(t)| dt < infinity;
3. the system is BIBO stable.

**Why (2) gives (3).** The output is the convolution x(t) = integral_0^t g(tau) d(t - tau) dtau, so

    |x(t)| <= integral_0^t |g(tau)| |d(t - tau)| dtau <= d_max * ||g||_1.            (4)

**Why it is the best possible bound.** Choose d(t - tau) = d_max * sign(g(tau)) for a time T. Then x(T) equals
d_max * integral_0^T |g|, which approaches d_max * ||g||_1. So ||g||_1 is the exact worst-case gain from the size
of the disturbance to the size of the deviation, and if ||g||_1 is infinite some bounded input makes x unbounded
(necessity).

**Computing ||g||_1.** Poles p_i of (2) are distinct here. Partial fractions give

    g(t) = sum_i r_i exp(p_i t),     r_i = N(p_i) / p'(p_i) = p_i / (3 a3 p_i^2 + 2 a2 p_i + a1)   (N(s) = s),

and ||g||_1 is the integral of |g| (trapezoid rule over 0 ... 20 / min|Re p_i|, long enough for the tail to
vanish). This is `bibo_analysis` in the code.

**Constant disturbance (final value theorem).** For d = D0 held constant, D(s) = D0 / s and

    x(inf) = lim_{s->0} s G(s) D0 / s = G(0) D0 = 0,

because of the s in the numerator of (2). Without the integral term (Ki = 0) the steady error would be
D0 / Kp instead of 0.

**Sinusoidal disturbance.** For d = A sin(w t), the steady response is |G(jw)| A. At 1.5 Hz (w = 9.4 rad/s) this is
small: for shoulder_pan |G(jw)| is about 0.0072 rad per N m, so 0.2 N m gives about 0.08 degrees (wrist_flex: 0.0125, 0.14 degrees,
which matches the 0.15 degree peak measured in the sine window).

## 7. Results

Disturbance used (`--disturb 0.2`, applied to every joint with alternating signs, starting 3 s after the move
starts when the arm has settled):

- 3 s - 4 s: constant torque of 0.2 N m (a "pulse"),
- 5 s - 7 s: sine of amplitude 0.2 N m at 1.5 Hz,
- zero otherwise. So |d(t)| <= 0.2 N m at all times: a bounded input.

Tuned gains, simulated in MuJoCo (full nonlinear arm):

| joint | ||g||_1 [rad / N m] | bound d_max ||g||_1 | measured peak deviation | final deviation |
|---|---|---|---|---|
| shoulder_pan | 0.0125 | 0.14 deg | 0.09 deg | 0.00 deg |
| shoulder_lift | 0.0121 | 0.14 deg | 0.09 deg | 0.00 deg |
| elbow_flex | 0.0184 | 0.21 deg | 0.13 deg | 0.00 deg |
| wrist_flex | 0.0219 | 0.25 deg | 0.15 deg | 0.00 deg |
| wrist_roll | 0.0221 | 0.25 deg | 0.16 deg | 0.00 deg |

Reading the table:

- The deviation is a fraction of a degree for a 180 degree move: a small, bounded response.
- Every measured peak is below its theoretical bound, as (4) promises. The bound is not reached because the
  pulse and sine are not the worst-case input of Section 6.
- The deviation returns to zero after the pulse and after the sine (integral action, Section 6).
- Doubling the disturbance doubles the deviation (0.5 N m: peaks 0.21 - 0.39 deg, bounds 0.35 - 0.63 deg). This
  proportionality is the linear BIBO gain at work.

Figure: `pid_disturbance_tuned.png`. Top left: the bounded input. Bottom left: the deviation of each joint with the
bound as dotted lines. Right: the closed-loop poles, all in the left half plane.

## 8. Why the untuned gains are not BIBO stable

Untuned gains: Kp = 20, Ki = 3000, Kd = 0. For shoulder_pan, (3) reads (1.5 + 0) * 20 = 30 versus
J Ki = 0.0277 * 3000 = 83. 30 < 83, so (3) fails. The poles are

    -67.3,   +6.6 +- j 39.6   (all joints: real part +4.6 ... +7.0, imaginary part about +-40).

Two poles lie in the right half plane: the linear system is unstable (oscillation frequency about 40 rad/s,
6 Hz, growing like e^(6.6 t)). ||g||_1 is infinite, so there is no bound K. In the simulation the growth stops
only because the motors saturate at 3.35 N m. The result is a **limit cycle** of about +-3 degrees that never dies
out, and the disturbance sits on top of it (peak deviation 3.3 - 4.2 degrees, final error up to 3.6 degrees). The
saturation bounds the signal, but that is a nonlinear effect, not BIBO stability.

## 9. Assumptions and limits

- **Decoupled joints.** The analysis treats each joint alone with J = M[j,j] at the goal pose. The off-diagonal
  inertia and Coriolis terms are ignored. The simulation includes them; the measured peaks stay below the bounds,
  so the approximation is adequate here. It is not a proof for the coupled arm. A complete proof would use the
  5x5 closed-loop matrix (an A matrix of dimension 15 including the integrators) and check that all its
  eigenvalues have negative real part.
- **Pose dependence.** J changes with the pose. J Ki < (b + Kd) Kp has a large margin for the tuned gains
  (the left side is 38 - 48 times the right side), so no reachable pose can break it. The bound values shift a little with pose.
- **Linear model.** BIBO stability is a linear concept. It holds while the motors do not saturate. Gravity torque
  plus disturbance plus the PID response must stay below 3.35 N m. For the 0.2 N m disturbance, the settled arm
  uses far less than the limit. A very large `--disturb` would saturate the motors and the linear bound would no
  longer apply.
- **Zero initial conditions.** The bound is for a disturbance starting from rest at the goal. The arm has settled
  to within about 0.05 degrees before the disturbance starts (the small offset at t = 2 s in the plot).
- **Discretization.** The simulator uses dt = 2 ms. The fastest closed-loop pole is about 111 rad/s, so
  dt * 111 = 0.22, small enough that the continuous-time analysis applies.

## 10. Implementation (`pid_demo.py`)

| part | what it does |
|---|---|
| `disturbance_shape(t)` | bounded signal |s| <= 1: the pulse, then the sine, else zero (constants `PULSE`, `SINE`, `SINE_HZ`) |
| `Simulation.step` | sets `data.qfrc_applied[:N] = amp * DISTURB_SIGN * shape(t)`, an external joint torque MuJoCo adds to the dynamics. The controller never sees it. |
| `bibo_analysis(model, q, kp, ki, kd)` | per joint: reads J (via `mj_mulM`) and b from MuJoCo, forms p(s), finds the poles with `numpy.roots`, tests (3), and integrates |g| to get ||g||_1 |
| `Simulation.report_disturbance` | prints measured peak and final deviation next to the bound |
| `plot_results` | saves the figure `pid_disturbance_<mode>.png` (Agg backend, so it never conflicts with the viewer) |
| `run_viewer` | the green target sphere turns red while the disturbance is active, so you can see the arm being pushed and recovering |
| `--disturb AMP` | amplitude in N m (default 0.2, 0 disables) |
| `--mode tuned / untuned` | selects the gain set (`load_gains`) |

## 11. How to reproduce

```bash
pip install mujoco numpy matplotlib
python pid_demo.py --mode tuned              # viewer: the sphere turns red during disturbances; plot saved after 10 s
python pid_demo.py --mode tuned --headless   # same, no window; prints the table and saves the plot
python pid_demo.py --mode untuned --headless # unstable gains: limit cycle, no bound
python pid_demo.py --mode tuned --disturb 0.5
```

The printed table and `pid_disturbance_<mode>.png` are produced at the end of the run, 9 s after the move
starts (plus the 1 s initial hold).
