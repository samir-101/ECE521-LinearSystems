# How the PID controls the arm, and how it was tuned

This note explains the controller in `pid_demo.py` and the tuning in `pid_rls_tuning.py`: the model, every
formula, the reasoning behind each design choice, and the numbers it produced. The stability and disturbance
analysis is in [BIBO_stability.md](BIBO_stability.md).

Contents: 1. The big picture, 2. The plant, 3. The control law, 4. Reducing the arm to simple joints,
5. What each term does, 6. Closed-loop transfer functions, 7. Why the untuned gains oscillate, 8. Tuning
(identification, pole placement, coupling check, grid search), 9. Results, 10. Limits, 11. How to rerun.

---

## 1. The big picture

```
 q_goal ──►(+)── e ──► PID ──► u ──►(+)──► motor torque ──► arm (MuJoCo) ──► q, q'
            ▲ −                    ▲                                          │
            │                      │ + g(q)  gravity feed-forward             │
            └──────────────────────┴──────────────────────────────────────────┘
                                   d (external torque, unknown to the controller) enters at the arm
```

The goal is to move five joints (shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll) from a start
pose to a goal pose, then hold it. One PID per joint, plus a gravity feed-forward, computes the motor torque
every simulation step (dt = 2 ms). The gains were chosen by identifying the arm's inertia and damping with
recursive least squares (RLS), placing the closed-loop poles analytically, and picking the best pole
choice by simulation.

## 2. The plant

The arm is the SO-101 model in `sim-engine/assets/so101_scene.xml`. `build_model()` in `pid_demo.py` changes it
in four ways:

- The five position servos are replaced by **torque motors** (`gear = 1`), so the PID output is the joint torque
  in N m. The torque is limited to **+-3.35 N m** (STS3215 servo limit).
- The box and bowl are removed.
- The arm collides with the table and floor but not with its own links.
- The base is bolted to the table (no collision).

Its dynamics are the standard rigid-body equation

    M(q) q'' + C(q, q') q' + D q' + g(q) = tau + d                                       (1)

| symbol | meaning |
|---|---|
| q, q' | joint angles [rad] and velocities [rad/s], 5 elements |
| M(q) | 5x5 mass (inertia) matrix, includes the rotor armature 0.02 kg m^2 |
| C(q, q') q' | Coriolis and centrifugal torques (small at the speeds here) |
| D | joint damping, diagonal, 1.5 N m s/rad on every arm joint |
| g(q) | gravity torque |
| tau | motor torque (the controller output, saturated at +-3.35 N m) |
| d | external disturbance torque (a payload, a push) |

MuJoCo's `Euler` integrator steps it with time step h = 0.002 s. It treats joint damping implicitly:

    (M + h D) v[k+1] = M v[k] + h (tau - bias)[k],        q[k+1] = q[k] + h v[k+1]       (2)

where `bias = C q' + g`. The implicit damping matters for the identification in Section 8.1.

## 3. The control law

`PID.__call__` computes, for each joint (vectors with one entry per joint):

    e   = q_ref - q
    tau = g(q) + Kp e + Ki * integral(e dt) - Kd q'                                      (3)
    tau <- clip(tau, -3.35, +3.35)

| piece | how it is computed in the code |
|---|---|
| g(q) | `PID.gravity`: copy q into a scratch `MjData`, set the velocity to 0, call `mj_forward`, read `qfrc_bias`. With q' = 0 the Coriolis term vanishes, so `qfrc_bias` is exactly g(q). |
| e | reference minus measured angle. The reference is the start pose for the first `HOLD_TIME = 1 s`, then jumps to the goal (a step). |
| integral | rectangle rule: `new_integral = integral + e * dt` |
| derivative | **on the measurement**: `-Kd * q'`, not `Kd * de/dt`. A step in the reference then does not create a torque spike. |
| saturation | `np.clip` to the motor limit |
| anti-windup | the integral is updated only for joints whose unclipped torque is below the limit (conditional integration). Without it, a long saturated move (the arm moving at full torque for about a second) would charge the integrator, and the arm would overshoot badly. |

The gains `Kp`, `Ki`, `Kd` are scalars (the same for every joint, the `untuned` set) or vectors with one value
per joint (the `tuned` set from `pid_gains.xml`).

The three PID units are: Kp [N m/rad], Ki [N m/(rad s)], Kd [N m s/rad].

## 4. Reducing the arm to simple joints

Insert (3) into (1). The feed-forward g(q) cancels gravity (it is evaluated at the measured q, so this is exact
up to model error). Writing w = Kp e + Ki integral(e) - Kd q' for the PID part:

    M(q) q'' + (C + D) q' = w + d.

Two simplifications give a model per joint j:

1. **Ignore coupling.** The off-diagonal terms of M are small: at the home pose the largest is 0.0076 kg m^2,
   against diagonal entries of 0.020 - 0.036. Coriolis terms are small at these speeds.
2. **Use the diagonal.** With m_j = M[j,j] and b_j = D[j,j]:

       m q'' + b q' = w + d.                                                              (4)

Each joint is therefore a **mass with viscous damping**: an integrator in series with a first-order lag. The
transfer function from torque to angle is 1 / (s (m s + b)).

The simplification is checked on the full coupled system in Section 8.3.

## 5. What each term does

| term | effect | too small | too large |
|---|---|---|---|
| Kp e | spring: pulls the joint to the goal, stiffness Kp N m/rad | slow, sags under load | fast, can oscillate |
| -Kd q' | adds damping b -> b + Kd; calms overshoot | oscillation | noise amplification, sluggish |
| Ki integral(e) | removes any constant error (a constant load, model error in g) | a constant load leaves a permanent offset | oscillation, instability |
| g(q) | removes the gravity load, so the PID only has to deal with motion, not with holding the arm up | the arm sags and the integral has to carry the whole weight | n/a |

Because (4) is a mass-damper, a P-only controller already has a steady error against a constant torque d:
e_ss = d / Kp. Adding Ki makes it exactly zero (Section 6).

## 6. Closed-loop transfer functions

Put (3) into (4) and take Laplace transforms, with Q_ref the reference and D the disturbance. The common
denominator is the **characteristic polynomial**

    p(s) = m s^3 + (b + Kd) s^2 + Kp s + Ki.                                             (5)

    Q(s) / Q_ref(s) = (Kp s + Ki) / p(s)          reference to angle
    Q(s) / D(s)     = s / p(s)                    disturbance to angle                   (6)

Consequences:

- **Zero steady-state error to a step** in either input. The reference path has a numerator Kp s + Ki that does
  not vanish at s = 0, and the denominator constant term is Ki, so the DC gain is Ki / Ki = 1. The disturbance
  path has a numerator with a factor s, so its DC gain is 0.
- **The reference path has a zero at s = -Ki/Kp.** A zero near a pole cancels it. With the tuned gains the
  zero (about -3.2 1/s) sits almost on top of the slow pole (-3.6 1/s), so the slow, integrator-driven mode is
  barely excited and the overshoot is small (0.2 - 0.3 degrees).
- **Stability** depends only on the roots of (5): the Routh-Hurwitz condition `(b + Kd) Kp > m Ki`. The next two
  sections use it for the untuned and the tuned gains.

## 7. Why the untuned gains oscillate

`UNTUNED = (Kp, Ki, Kd) = (20, 3000, 0)` was chosen to oscillate, to contrast with the tuned set.

For shoulder_pan, m = 0.0349 and b = 1.5. The Routh condition compares (b + Kd) Kp = 1.5 x 20 = 30 with
m Ki = 0.0349 x 3000 = 105. 30 < 105: the condition fails and two poles move into the right half plane (about
+6.6 +- j39.6 1/s). The loop is unstable: the integrator's phase lag is not countered by any damping or
stiffness. The motor limit stops the growth and the arm settles into a limit cycle of about +-3 degrees.

The same coupled-system check (Section 8.3) gives a largest real part of +8.2 1/s for the untuned gains.

## 8. How the gains were tuned (`pid_rls_tuning.py`)

The pipeline:

    excite the arm -> RLS identifies M, D -> pole placement gives Kp, Ki, Kd for each (omega, rho)
    -> check the coupled system is stable -> simulate every (omega, rho) on training moves -> keep the best
    -> validate on different test moves -> write pid_gains.xml

### 8.1 Identification with recursive least squares

**Goal:** find M and D without reading them from the model, as one would for a real arm.

**Experiment** (`identify`): at the home pose HOME = (0, 0, -0.3, -0.3, 0) rad, for 10 s (5000 steps), apply

    tau = g(q) + kick - 5 (q - HOME)

with gravity compensation, a weak pull back to home (so the arm stays near the pose where it is linear), and a
random `kick`, a +-0.5 N m torque on each joint held for 5-40 steps (10-80 ms) and then re-drawn. This is
broadband excitation: it contains all the frequencies needed to see both the inertia and the damping.

**Model.** Near rest, with gravity compensated, equation (2) gives

    v[k+1] = Phi v[k] + Gam w[k],      Phi = (M + hD)^-1 M,      Gam = h (M + hD)^-1,     (7)

where v = q' and w = tau - g(q). This is linear in the unknown matrices Phi and Gam. Stacking
`phi = [v[k]; w[k]]` (10 numbers) and `y = v[k+1]`, we have y = Theta^T phi with Theta = [Phi^T; Gam^T]
(10 x 5).

**RLS update** (the `RLS` class, forgetting factor lambda = 1, initial P = 10^6 I, meaning "no prior"):

    K     = P phi / (lambda + phi^T P phi)             gain
    eps   = y - Theta^T phi                            prediction error
    Theta <- Theta + K eps^T                           correct the parameters
    P     <- (P - K phi^T P) / lambda                  update the covariance (kept symmetric)

At every step this is the exact least-squares solution to all data so far, without storing it.

**Recover M and D.** From (7): Gam^-1 = (M + hD) / h and Phi = (M + hD)^-1 M, so

    M = h Gam^-1 Phi,        D = Gam^-1 (I - Phi).                                      (8)

**Result** (the diagonal; true values read from MuJoCo):

| joint | M identified | M true | D identified | D true |
|---|---|---|---|---|
| shoulder_pan | 0.0349 | 0.0350 | 1.5001 | 1.5 |
| shoulder_lift | 0.0360 | 0.0361 | 1.5000 | 1.5 |
| elbow_flex | 0.0241 | 0.0241 | 1.5001 | 1.5 |
| wrist_flex | 0.0203 | 0.0203 | 1.5000 | 1.5 |
| wrist_roll | 0.0201 | 0.0201 | 1.5000 | 1.5 |

The full 5x5 matrices match the true ones to within 0.09 % (M) and 0.02 % (D). The identified diagonals are saved
in `pid_gains.xml` under `<identified_model>`.

### 8.2 Pole placement

Choose where the closed-loop poles go, then solve for the gains. For joint (4) the polynomial (5) is cubic. Ask
for a double pole at -omega and a third pole at -rho omega:

    m s^3 + (b + Kd) s^2 + Kp s + Ki  =  m (s + omega)^2 (s + rho omega).

Expand the right-hand side:

    (s + omega)^2 (s + rho omega) = s^3 + (2 + rho) omega s^2 + (1 + 2 rho) omega^2 s + rho omega^3.

Match coefficients:

    Kp = m omega^2 (1 + 2 rho)
    Ki = m rho omega^3                                                                     (9)
    Kd = m omega (2 + rho) - b

(`place_poles`.) Meaning of the two design numbers:

- **omega** [rad/s]: speed of the two fast poles, the bandwidth of the position loop. Larger means a stiffer, faster
  arm and larger torques.
- **rho** (the `ratio`): the integral pole is rho times slower than the fast poles. Small rho means a slow
  integral action: gentle, little overshoot, slow removal of constant loads. Large rho means a fast integral,
  quicker load rejection, more oscillation risk.

Kd must not be negative. A negative Kd would cancel the joint's natural damping, which is a bad idea (it makes
the loop fragile). Kd >= 0 requires omega >= b / (m (2 + rho)); the code raises omega per joint to that minimum
when needed (`np.maximum`). For example, wrist_roll with rho = 0.06 needs omega >= 1.5 / (0.0201 x 2.06) = 36 rad/s.

**Worked example, shoulder_pan, omega = 60, rho = 0.06, m = 0.0349, b = 1.5:**

    Kp = 0.0349 x 3600 x (1 + 0.12)       = 140.7 N m/rad
    Ki = 0.0349 x 216000 x 0.06           = 452.3 N m/(rad s)
    Kd = 0.0349 x 60 x 2.06 - 1.5         =   2.81 N m s/rad

These are the numbers in `pid_gains.xml`. Check the Routh condition: (1.5 + 2.81) 140.7 = 606 >> 0.0349 x 452 = 15.8.
The design poles are -60, -60, -3.6.

### 8.3 Check the coupling that pole placement ignored

Pole placement treats the joints separately. `closed_loop_poles` checks all five joints together, with the full
matrices M and D. With the state x = [q - q_ref; q'; integral(q - q_ref)] (15 numbers) and diagonal gain matrices
Kp, Ki, Kd, the closed loop of (1) (linearized) is

    x' = [ 0           I               0        ]
         [ -M^-1 Kp   -M^-1 (D + Kd)  -M^-1 Ki  ]  x                                       (10)
         [ I           0               0        ]

Its eigenvalues are the true coupled poles. A candidate is discarded if any has a real part >= 0.

For the tuned gains (true M and D at HOME), all 15 are stable:

    5 slow poles:  -3.60 (a cluster from -3.596 to -3.604)
    10 fast poles: -124.1, -69.1, -68.1, -59.1 +- j7.4, -53.6, -53.0, -46.6 +- j25.5, -39.1

The five double poles at -60 spread out between -39 and -124 because of the coupling; none moves anywhere near
the imaginary axis. The simplification of Section 4 is therefore safe here. For the untuned gains the largest
real part is +8.2 1/s (unstable).

### 8.4 Search the (omega, rho) grid in simulation

Formulas (9) give a two-parameter family. The best member is chosen by simulating moves (`simulate`, `score`):

- **Grid:** omega in {15, 20, 25, 30, 35, 40, 50, 60, 80} rad/s, rho in {0.01, 0.03, 0.06, 0.1, 0.15, 0.2,
  0.3, 0.45, 0.6}. That is 81 candidates.
- **Training moves** (start -> goal, degrees):
  (0, 0, -17, -17, 0) -> (30, -20, -30, 0, 0);
  (0, 0, -17, -17, 0) -> (-45, -40, -60, 30, 45);
  (40, -50, -30, 20, -30) -> (-20, -20, -50, -10, 30).
- **Each run:** 2 s to reach the goal, then at t = 2 s an unknown load of -0.2 N m on every joint is switched on
  for 1.5 s (about a 100 g payload at 20 cm).
- **Cost** (smaller is better; units: degree seconds):

      cost = IAE + 0.1 * overshoot + 2 * effort

  | term | definition |
  |---|---|
  | IAE | integral of the absolute joint error over the whole run (move and load), in degrees x seconds, averaged over joints |
  | overshoot | mean over joints of the largest excursion past the goal, in degrees |
  | effort | integral over time of the mean squared torque beyond the gravity torque, (tau - g)^2, in (N m)^2 s |
  | weights | `OVERSHOOT_WEIGHT` = 0.1, `EFFORT_WEIGHT` = 2.0 |

  The effort term plays the role of R in LQR. Without it the highest gains on the grid would always win, since a
  larger Kp always lowers the error but asks for more torque. The weight 2 is a design choice; larger gives gentler
  gains (`--effort`).
- **Rejected:** any candidate with an unstable coupled system (8.3), or in which the arm touches the table or floor.

**Result.** The cost surface is flat near its minimum (the costs on the training moves):

| omega \ rho | 0.01 | 0.03 | 0.06 | 0.1 | 0.15 | 0.2 | 0.3 | 0.45 | 0.6 |
|---|---|---|---|---|---|---|---|---|---|
| 15 | 12.45 | 12.45 | 12.40 | 12.33 | 12.29 | 12.27 | 12.25 | 12.24 | 12.23 |
| 25 | 12.35 | 12.33 | 12.27 | 12.21 | 12.17 | 12.15 | 12.15 | 12.14 | 12.13 |
| 40 | 12.14 | 12.12 | 12.07 | 12.05 | 12.05 | 12.05 | 12.05 | 12.07 | 12.07 |
| 50 | 12.06 | 12.04 | 12.02 | 12.01 | 12.02 | 12.03 | 12.05 | 12.06 | 12.08 |
| **60** | 12.03 | 12.01 | **12.00** | 12.01 | 12.02 | 12.03 | 12.06 | 12.08 | 12.09 |
| 80 | 12.03 | 12.02 | 12.02 | 12.03 | 12.06 | 12.07 | 12.09 | 12.12 | 12.14 |

The minimum is **omega = 60 rad/s, rho = 0.06, cost 12.005**: it is an interior point, not on the edge of the
grid. Honest reading of the table: the whole valley between omega 40 and 80 is within about 1.2 % of the best, and even
omega = 15 is within 4 %. The choice is not delicate, which is a good property.

Why the surface is so flat: a large part of the cost comes from the **motor limit**. For a move of tens of degrees
the PID asks for more than 3.35 N m at the start of the move, the motors saturate, and the arm moves at full torque
regardless of the gains (with the default demo move, the settling time of shoulder_pan stays 1.42 s for Kp from 100
to 2000). The gains only matter near the goal and for the load.

### 8.5 Validation on moves the search never saw

TEST moves (`pid_rls_tuning.py`): (0, 0, -17, -17, 0) -> (60, -30, -40, 20, 0); (-30, -60, -30, 0, -45) ->
(20, -20, -60, 45, 15); (50, -35, -70, 10, 60) -> (10, -60, -20, -20, 0). The numbers are the worst case over all
joints and moves, except the cost (average):

| moves | gains | cost | overshoot | settling | load error |
|---|---|---|---|---|---|
| training | untuned | 62.5 | 4.48 deg | 2.00 s (never) | 4.42 deg |
| training | tuned | 12.0 | 0.32 deg | 0.49 s | 0.13 deg |
| test | untuned | 64.5 | 4.44 deg | 2.00 s (never) | 4.33 deg |
| test | tuned | 14.3 | 0.30 deg | 0.49 s | 0.13 deg |

Training and test results are similar, so the gains are not over-fitted to the three training moves.

### 8.6 Output

`save_xml` writes `pid_gains.xml`: per-joint `kp`, `ki`, `kd`, the identified inertia and damping, and the tuning
choice (omega = 60, rho = 0.06, cost 12.0048, effort weight 2). `pid_demo.py --mode tuned` reads the gains from it
(`load_gains`).

| joint | Kp | Ki | Kd |
|---|---|---|---|
| shoulder_pan | 140.7 | 452.3 | 2.81 |
| shoulder_lift | 145.3 | 467.2 | 2.96 |
| elbow_flex | 97.2 | 312.6 | 1.48 |
| wrist_flex | 81.8 | 263.0 | 1.01 |
| wrist_roll | 80.9 | 260.1 | 0.98 |

Joints with smaller inertia get smaller gains, as (9) says (every gain is proportional to m).

## 9. Results with the default demo move

`python pid_demo.py --mode tuned --headless` (start (-90, -60, -20, -60, -90), goal (90, 30, -120, 60, 90), a
180 degree swing on the pan joint):

| joint | final error | overshoot | settling (within 1 degree) |
|---|---|---|---|
| shoulder_pan | 0.00 deg | 0.23 deg | 1.43 s |
| shoulder_lift | 0.00 deg | 0.29 deg | 0.64 s |
| elbow_flex | 0.00 deg | 0.21 deg | 0.83 s |
| wrist_flex | 0.00 deg | 0.24 deg | 0.95 s |
| wrist_roll | 0.00 deg | 0.24 deg | 1.42 s |

Untuned: the same move ends with errors of up to about 3.5 degrees and an overshoot of 3 - 4 degrees, and most joints never settle.

## 10. Limits

- **Identified at one pose.** M(q) changes with the configuration. The inertia of shoulder_pan is 0.0349 at HOME and
  0.0277 at the demo goal pose, 20 % less. The stability margin in (3) is large enough that this does not matter,
  but the closed-loop poles move with the pose. A gain-scheduled or computed-torque controller would remove this.
- **Gravity compensation uses the exact model.** On a real arm, g(q) is not exact. The integral term takes over
  the model error; this is why the integrator is kept.
- **Independent joints.** Decentralized PID ignores coupling, which Section 8.3 shows is acceptable here.
- **Idealized sensing.** Angles and velocities are noise-free and have no delay. With a noisy velocity signal,
  Kd would need a filter.
- **Torque limit.** The linear analysis holds only below 3.35 N m. Large moves saturate, and anti-windup is what
  keeps them clean.
- **Cost design is a choice.** The weights (overshoot 0.1, effort 2) and the grid are design choices; different
  weights give different, equally valid gains. Use `--effort` to see the trade-off.

## 11. How to rerun

```bash
python pid_rls_tuning.py                 # identify, search, validate, rewrite pid_gains.xml
python pid_rls_tuning.py --effort 5      # gentler gains
python pid_demo.py --mode tuned          # use the saved gains (viewer)
python pid_demo.py --mode tuned --headless
python pid_demo.py --mode untuned --headless
```

`pid_rls_tuning.py` was written for MuJoCo 3.x (the README tests 3.5.0): the printout in step 1 reads the true
mass matrix with `data.qM`, which MuJoCo 4.x renamed. I reproduced the numbers in this note with the same functions
(`identify`, `place_poles`, `closed_loop_poles`, `score`) on MuJoCo 4.1, reading the true mass matrix with
`mj_mulM` instead. The results matched `pid_gains.xml` exactly.

Related: [BIBO_stability.md](BIBO_stability.md) (stability under disturbance), `linearization/` (the symbolic
linearization of the arm).
