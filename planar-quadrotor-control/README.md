# Planar Quadrotor: Cascaded Control, Frequency-Domain Margins and Monte Carlo Robustness

A single-file Python project: a nonlinear planar quadrotor simulation, a cascaded PID autopilot, linearisation about hover with Bode plots and stability margins, and a Monte Carlo robustness study.

> **Scope.** Planar 3-DOF model (x, z, pitch) with total thrust and pitching torque as inputs. Parameters are illustrative values for a ~1.2 kg research quadrotor, not a specific product.

## What it does

1. **Dynamics:** rigid body with linear drag relative to the wind, a CG offset (a constant torque bias proportional to thrust), first-order motor lag, and thrust and torque saturation. RK4 at dt = 5 ms.
2. **Cascaded autopilot** (runs on the *nominal* vehicle, so mismatch is tested):
   - Altitude PID produces a desired vertical acceleration, converted to thrust and divided by cos(tilt).
   - Position PID produces a desired horizontal acceleration, converted to a tilt command (x'' ≈ g·theta).
   - Attitude PID produces the torque, with the derivative term taken from the gyro.
   - Each loop is set from a natural frequency and damping ratio (kp = wn², kd = 2·zeta·wn). Integrators are clamped and only active near the target, to prevent windup.
3. **Linearisation about hover:** numerical Jacobians, checked against a hand derivation. Each loop is broken at the plant input and the open-loop frequency response is computed. The position loop is evaluated with the attitude loop closed.
4. **Monte Carlo (200 paired flights):** random mass, inertia, drag, CG offset, motor lag, steady wind and gusts, plus sensor noise. Each flight is repeated with and without integral action.

## Results

**Loop margins at hover** (from the linearised model, including motor lag)

| Loop | Crossover | Phase margin | Delay margin | Peak sensitivity |
|---|---|---|---|---|
| Attitude (inner) | 16.8 rad/s | 45° | 46 ms | 1.49 |
| Altitude | 7.3 rad/s | 62° | 149 ms | 1.18 |
| Position (outer) | 5.6 rad/s | 69° | 216 ms | 1.50 |

**Monte Carlo, 200 paired flights** (mission: climb to 1 m, then move to (2 m, 1.5 m) at t = 4 s)

| | PID (integral on) | PD (integral off) |
|---|---|---|
| Median final position error | 2.6 cm | 12.4 cm |
| 95th percentile final error | 3.5 cm | 31.3 cm |
| Median overshoot | 6.3% | 4.3% |
| Median settling time (to 10 cm) | 5.4 s | 3.1 s |
| 95th percentile peak tilt | 21° | 20° |
| Failed flights | 1.5% (3/200) | 1.5% (3/200) |

**Trade-offs, stated honestly**
- Integral action removes the constant offsets from wind drag and CG-offset torque, but it slows settling and adds overshoot.
- All three failures occur with large CG offsets (more than about 2 cm), where the bias torque `T × offset` approaches the 0.4 N·m torque limit. This is an actuator-authority limit, not a tuning problem, and integral action cannot help.
- The attitude bandwidth is limited by the 30 ms motor lag. A first design with wn = 18 rad/s had only a 30° phase margin, so I lowered it to 10 rad/s.

## Validation

`python quadrotor_control.py --selftest` (or `pytest quadrotor_control.py`) runs 9 checks:
- Hover is an equilibrium.
- Free fall and pure-torque spin-up match closed-form solutions.
- The numerical linearisation matches the hand-derived A and B matrices.
- Commands respect actuator limits.
- All loops have phase margin above 40° and peak sensitivity below 2.5.
- The no-wind flight converges.
- Integral action removes the wind offset.
- Runs are reproducible.

## Limitations

- Planar only: no roll, yaw or cross-coupling.
- Linear drag, no rotor aerodynamics, no ground effect.
- Linearised margins are valid near hover and not during aggressive manoeuvres. The position-step flight reaches about 18° of tilt.
- Margins are computed loop by loop, not as a full multivariable analysis.
- Parameters are illustrative.

## Run

```bash
pip install -r requirements.txt
python quadrotor_control.py              # figures in outputs/ and results.json
python quadrotor_control.py --n 200      # more Monte Carlo flights
python quadrotor_control.py --selftest
```

Figures: `outputs/01_flight.png`, `outputs/02_bode_margins.png`, `outputs/03_monte_carlo.png`.
