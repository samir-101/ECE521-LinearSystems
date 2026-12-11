# ECE521-LinearSystems

PID control of a 5-DOF robot arm, simulated in MuJoCo.

## Requirements

Tested on Linux with Python 3.12 and these packages:

| Package | Tested version | Used for |
|---|---|---|
| `mujoco` | 3.5.0 | Physics simulation and viewer |
| `numpy` | 2.5.5 | Numerical calculations |
| `matplotlib` | any recent | Only for the disturbance plot |
| `sympy` | 1.14.0 | Only for `linearization/derive_dynamics.py` |

Create a conda environment and install the packages needed for the simulation:

```bash
conda create -n roboArm python=3.12
conda activate roboArm
pip install mujoco numpy matplotlib
```

To re-run the linearization as well:

```bash
pip install sympy
```

## Run the simulation

Run from the top folder of this repository:

```bash
python pid_demo.py --start 0 0 -17 -17 0 --goal 60 -30 -40 20 0
```

The values are joint angles in degrees: pan, lift, elbow, wrist flex, wrist roll.
Run `python pid_demo.py` without arguments to be asked for both positions, or
`python pid_demo.py --help` to see all options.

On macOS, use `mjpython` instead of `python`, because the MuJoCo viewer requires it.

## Gains and the BIBO stability demo

`--mode untuned` (default) uses deliberately oscillatory gains. `--mode tuned` uses the gains in `pid_gains.xml`.
After the arm settles, a bounded disturbance torque (`--disturb`, default 0.2 N m, 0 = off) is applied to every joint.
With the tuned gains the arm deviates by only a fraction of a degree and returns to the goal. A plot is saved as
`pid_disturbance_<mode>.png`, and the viewer's target sphere turns red while the arm is being disturbed.
The theory is in [BIBO_stability.md](BIBO_stability.md).

```bash
python pid_demo.py --mode tuned
```
