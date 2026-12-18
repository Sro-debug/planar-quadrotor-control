"""Planar quadrotor: nonlinear simulation, cascaded PID autopilot, frequency-domain margins, Monte Carlo robustness.

Single-file project. Run:

    python quadrotor_control.py              # demo flight + Bode margins + Monte Carlo (figures in outputs/)
    python quadrotor_control.py --n 200      # more Monte Carlo flights
    python quadrotor_control.py --selftest   # validation checks (also works with: pytest quadrotor_control.py)

Model: planar 3-DOF rigid body (x, z, pitch theta) with total thrust T and pitching torque tau as the inputs.
All numbers are illustrative values for a ~1.2 kg research quadrotor.

Sections
    1. Vehicle and dynamics        4. Linearisation about hover and loop margins
    2. Cascaded autopilot          5. Monte Carlo robustness study
    3. Simulation and metrics      6. Plots, self-tests, command line
"""
import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

G = 9.81
OUT = Path(__file__).resolve().parent / "outputs"


# =====================================================================================================
# 1. Vehicle and dynamics
# =====================================================================================================
@dataclass
class Quad:
    m: float = 1.2             # kg
    inertia: float = 0.015     # kg m^2, pitch axis
    drag: float = 0.25         # N s/m, linear drag on velocity relative to the air
    cg_offset: float = 0.0     # m, CG displaced from the thrust line -> torque = T * cg_offset (disturbance)
    tau_act: float = 0.03      # s, first-order lag of the motors (thrust and torque)
    t_max: float = 26.0        # N, maximum total thrust (about 2.2x hover for the nominal mass)
    torque_max: float = 0.4    # N m


def derivs(p, s, u, wind_x):
    """Time derivative of the 8-state vector s = (x, z, vx, vz, theta, q, T, tau).

    theta is the pitch angle, positive tilting the thrust toward +x, so x'' = T sin(theta)/m.
    u = (T_cmd, tau_cmd); T and tau are the actual (lagged) motor outputs.
    """
    x, z, vx, vz, th, q, T, tau = s
    t_cmd, tau_cmd = u
    ax = (T * math.sin(th) + p.drag * (wind_x - vx)) / p.m
    az = (T * math.cos(th) - p.drag * vz) / p.m - G
    qd = (tau + T * p.cg_offset) / p.inertia
    return (vx, vz, ax, az, q, qd, (t_cmd - T) / p.tau_act, (tau_cmd - tau) / p.tau_act)


def rk4(p, s, u, wind_x, dt):
    def add(a, b, k):
        return tuple(ai + k * bi for ai, bi in zip(a, b))
    k1 = derivs(p, s, u, wind_x)
    k2 = derivs(p, add(s, k1, dt / 2), u, wind_x)
    k3 = derivs(p, add(s, k2, dt / 2), u, wind_x)
    k4 = derivs(p, add(s, k3, dt), u, wind_x)
    return tuple(si + dt / 6 * (a + 2 * b + 2 * c + d) for si, a, b, c, d in zip(s, k1, k2, k3, k4))


@dataclass
class Wind:
    speed: float = 0.0       # m/s, steady wind blowing toward +x
    gust_amp: float = 0.0    # m/s, extra speed at the peak of a 1-cos gust
    gust_start: float = 6.0  # s
    gust_dur: float = 2.0    # s

    def at(self, t):
        w = self.speed
        if self.gust_start <= t <= self.gust_start + self.gust_dur:
            w += 0.5 * self.gust_amp * (1 - math.cos(2 * math.pi * (t - self.gust_start) / self.gust_dur))
        return w


# =====================================================================================================
# 2. Cascaded autopilot:  position PID -> attitude command,  altitude PID -> thrust,  attitude PID -> torque
# =====================================================================================================
@dataclass
class Gains:
    """Each loop is set from a natural frequency and damping ratio: kp = wn^2, kd = 2 zeta wn.

    The attitude loop is the fast inner loop; the position loop is 4x slower so the two do not fight.
    Attitude bandwidth is limited by the 30 ms motor lag: a first design with wn = 18 rad/s gave only a 30 degree
    phase margin, so it was lowered to 10 rad/s (45 degrees).
    """
    wn_z: float = 4.0
    zeta_z: float = 0.9
    ki_z: float = 4.0
    wn_x: float = 2.5
    zeta_x: float = 0.9
    ki_x: float = 2.0
    wn_th: float = 10.0
    zeta_th: float = 0.9
    ki_th: float = 30.0
    theta_max: float = math.radians(25.0)

    @property
    def kp_z(self): return self.wn_z ** 2
    @property
    def kd_z(self): return 2 * self.zeta_z * self.wn_z
    @property
    def kp_x(self): return self.wn_x ** 2
    @property
    def kd_x(self): return 2 * self.zeta_x * self.wn_x
    @property
    def kp_th(self): return self.wn_th ** 2
    @property
    def kd_th(self): return 2 * self.zeta_th * self.wn_th


class Autopilot:
    """Runs on the NOMINAL vehicle (m, I) so Monte Carlo tests robustness to model error."""

    def __init__(self, nominal: Quad, gains: Gains, use_integral=True):
        self.q = nominal
        self.g = gains if use_integral else replace(gains, ki_z=0.0, ki_x=0.0, ki_th=0.0)
        self.int_z = self.int_x = self.int_th = 0.0
        self.clipped = False

    def update(self, meas, ref, dt):
        """meas = (x, z, vx, vz, theta, q); ref = (x_ref, z_ref). Returns (T_cmd, tau_cmd, theta_cmd)."""
        x, z, vx, vz, th, q = meas
        k, n = self.g, self.q

        # altitude loop: PID gives a desired vertical acceleration, divided out through the tilt
        e_z = ref[1] - z
        if abs(e_z) < 0.4:
            self.int_z = _clamp(self.int_z + e_z * dt, 5.0 / max(k.ki_z, 1e-9))
        a_z = k.kp_z * e_z + k.ki_z * self.int_z - k.kd_z * vz
        t_cmd = n.m * (G + a_z) / max(math.cos(th), 0.5)

        # position loop: desired horizontal acceleration -> tilt command (x'' ~ g theta)
        e_x = ref[0] - x
        if abs(e_x) < 0.6:    # integrate only near the target: stops windup (overshoot) during large moves
            self.int_x = _clamp(self.int_x + e_x * dt, 3.0 / max(k.ki_x, 1e-9))
        a_x = k.kp_x * e_x + k.ki_x * self.int_x - k.kd_x * vx
        th_cmd = _clamp(math.atan(a_x / G), k.theta_max)

        # attitude loop: PID on tilt, derivative taken from the gyro; torque = inertia * desired angular acceleration
        e_th = th_cmd - th
        self.int_th = _clamp(self.int_th + e_th * dt, 10.0 / max(k.ki_th, 1e-9))
        alpha = k.kp_th * e_th + k.ki_th * self.int_th - k.kd_th * q
        tau_cmd = n.inertia * alpha

        t_sat = min(max(t_cmd, 0.0), n.t_max)
        tau_sat = _clamp(tau_cmd, n.torque_max)
        self.clipped = (t_sat != t_cmd) or (tau_sat != tau_cmd)
        return t_sat, tau_sat, th_cmd


def _clamp(v, lim):
    return max(-lim, min(lim, v))


# =====================================================================================================
# 3. Simulation and metrics
# =====================================================================================================
SENSOR_SIGMA = np.array([0.01, 0.01, 0.03, 0.03, math.radians(0.2), math.radians(0.5)])  # x z vx vz theta q
X_STEP, Z_HOLD, Z_STEP, STEP_TIME = 2.0, 1.0, 1.5, 4.0   # mission: climb to 1 m, then move to (2 m, 1.5 m) at t = 4 s


def simulate(p, nominal=None, gains=None, wind=None, use_integral=True, noise=True, seed=0, t_end=14.0, dt=0.005,
             ref_tau=0.6):
    nominal = nominal or Quad()
    gains = gains or Gains()
    wind = wind or Wind()
    rng = np.random.default_rng(seed)
    ap = Autopilot(nominal, gains, use_integral)
    s = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, p.m * G, 0.0)    # starts hovering at the origin
    rf = [0.0, 0.0]                                       # smoothed reference (prevents saturating on a raw step)
    n = int(round(t_end / dt))
    rec = {k: np.zeros(n) for k in ("t", "x", "z", "th", "T", "tau", "th_cmd", "xr", "zr", "clip")}
    for i in range(n):
        t = i * dt
        raw = (0.0, Z_HOLD) if t < STEP_TIME else (X_STEP, Z_STEP)
        rf[0] += (raw[0] - rf[0]) * dt / ref_tau
        rf[1] += (raw[1] - rf[1]) * dt / ref_tau
        meas = np.array(s[:6]) + (rng.normal(0, 1, 6) * SENSOR_SIGMA if noise else 0.0)
        t_cmd, tau_cmd, th_cmd = ap.update(tuple(meas), tuple(rf), dt)
        for k, v in zip(rec, (t, s[0], s[1], s[4], s[6], s[7], th_cmd, rf[0], rf[1], float(ap.clipped))):
            rec[k][i] = v
        s = rk4(p, s, (t_cmd, tau_cmd), wind.at(t), dt)
        if abs(s[4]) > math.radians(80) or not math.isfinite(s[0]):   # flipped: stop, flagged as a failure below
            for k in rec:
                rec[k] = rec[k][: i + 1]
            break
    return rec, metrics(rec, t_end)


def metrics(r, t_end):
    t = r["t"]
    after = t >= STEP_TIME
    err = np.hypot(r["x"] - X_STEP, r["z"] - Z_STEP)
    last = t > t_end - 3.0
    over = max(0.0, (r["x"][after].max() - X_STEP) / X_STEP * 100) if after.any() else 0.0
    bad = np.where(err[after] > 0.1)[0]
    settle = float("inf") if (len(bad) and bad[-1] == after.sum() - 1) else (
        (t[after][bad[-1]] - STEP_TIME) if len(bad) else 0.0)
    flipped = len(t) < int(round(t_end / (t[1] - t[0] if len(t) > 1 else 1)))
    steady = float(err[last].mean()) if last.any() else float("inf")
    return {
        "steady_error_m": steady,
        "overshoot_pct": over,
        "settling_time_s": settle,
        "max_tilt_deg": float(np.degrees(np.abs(r["th"]).max())),
        "clipped_fraction": float(r["clip"].mean()),
        "failed": bool(flipped or steady > 0.5),
    }


# =====================================================================================================
# 4. Linearisation about hover and loop margins
# =====================================================================================================
def linearise(p, eps=1e-6):
    """Numerical Jacobians of the 6-state model (x, z, vx, vz, theta, q) with inputs (T, tau) at hover."""
    def f(s6, u):
        s8 = tuple(s6) + (u[0], u[1])
        return np.array(derivs(p, s8, u, 0.0)[:6])
    s0, u0 = np.zeros(6), np.array([p.m * G, 0.0])
    A = np.zeros((6, 6))
    B = np.zeros((6, 2))
    for j in range(6):
        d = np.zeros(6)
        d[j] = eps
        A[:, j] = (f(s0 + d, u0) - f(s0 - d, u0)) / (2 * eps)
    for j in range(2):
        d = np.zeros(2)
        d[j] = eps
        B[:, j] = (f(s0, u0 + d) - f(s0, u0 - d)) / (2 * eps)
    return A, B


def loop_gains(p, nominal, gains, w):
    """Open-loop frequency responses L(jw) of the three loops, each broken at the plant input.

    Plant transfer functions come from the numerical linearisation, C (sI - A)^-1 B, then the controller and the
    motor lag are multiplied in. The position loop is evaluated with the attitude loop closed.
    """
    A, B = linearise(p)
    s = 1j * w
    I6 = np.eye(6)
    resp = np.array([np.linalg.solve(si * I6 - A, B) for si in s])      # (nw, 6, 2)
    G_z_T = resp[:, 1, 0]
    G_th_tau = resp[:, 4, 1]
    lag = 1.0 / (p.tau_act * s + 1.0)
    pid = lambda kp, ki, kd: kp + ki / s + kd * s
    k = gains
    L_th = nominal.inertia * pid(k.kp_th, k.ki_th, k.kd_th) * lag * G_th_tau
    L_z = nominal.m * pid(k.kp_z, k.ki_z, k.kd_z) * lag * G_z_T
    theta_cl = L_th / (1.0 + L_th)                                       # theta / theta_cmd with the inner loop closed
    G_x_th = A[2, 4] / (s * (s - A[2, 2]))                               # x / theta from the linearised vx equation
    L_x = pid(k.kp_x, k.ki_x, k.kd_x) / G * theta_cl * G_x_th
    return {"Attitude (inner)": L_th, "Altitude": L_z, "Position (outer)": L_x}


def margins(w, L):
    """Gain crossover, phase margin, gain margins (up and down), delay margin and peak sensitivity of a loop L(jw)."""
    mag = np.abs(L)
    ph = np.degrees(np.unwrap(np.angle(L)))
    while ph[0] > 0:
        ph -= 360.0
    lw = np.log10(w)
    cross = lambda y, level: np.where(np.diff(np.sign(y - level)) != 0)[0]
    interp = lambda y, i, level: lw[i] + (level - y[i]) / (y[i + 1] - y[i]) * (lw[i + 1] - lw[i])
    gc = [i for i in cross(np.log10(mag), 0.0) if mag[i] > mag[i + 1]]
    out = {"gain_crossover_rad_s": None, "phase_margin_deg": None, "gain_margin_up_db": None,
           "gain_margin_down_db": None, "delay_margin_ms": None}
    if gc:
        i = gc[-1]
        wc = 10 ** interp(np.log10(mag), i, 0.0)
        phc = np.interp(math.log10(wc), lw, ph)
        out["gain_crossover_rad_s"] = float(wc)
        out["phase_margin_deg"] = float(180.0 + phc)
        out["delay_margin_ms"] = float(math.radians(180.0 + phc) / wc * 1000)
        for j in cross(ph, -180.0):
            wp = 10 ** interp(ph, j, -180.0)
            gm = -20 * math.log10(np.interp(math.log10(wp), lw, mag))
            if wp > wc:     # gain can RISE by gm dB before instability
                out["gain_margin_up_db"] = gm if out["gain_margin_up_db"] is None else min(out["gain_margin_up_db"], gm)
            else:           # conditionally stable (integrators): gain can FALL by -gm dB before instability
                out["gain_margin_down_db"] = -gm if out["gain_margin_down_db"] is None else min(
                    out["gain_margin_down_db"], -gm)
    out["peak_sensitivity"] = float(np.max(1.0 / np.abs(1.0 + L)))
    return out


# =====================================================================================================
# 5. Monte Carlo robustness study (paired: same random flight with and without integral action)
# =====================================================================================================
def draw(i, base_seed=7):
    rng = np.random.default_rng([base_seed, i])
    p = Quad(m=float(np.clip(rng.normal(1.2, 0.12), 0.8, 1.6)),
             inertia=float(np.clip(rng.normal(0.015, 0.003), 0.007, 0.025)),
             drag=float(np.clip(rng.normal(0.25, 0.05), 0.05, 0.5)),
             cg_offset=float(rng.normal(0.0, 0.01)),
             tau_act=float(np.clip(rng.normal(0.03, 0.005), 0.015, 0.05)))
    w = Wind(speed=float(rng.uniform(0, 3)), gust_amp=float(rng.uniform(0, 2)), gust_start=float(rng.uniform(6, 9)))
    return p, w


def one_flight(i):
    p, w = draw(i)
    rows = []
    for use_i in (True, False):
        _, m = simulate(p, nominal=Quad(), wind=w, use_integral=use_i, seed=i)
        rows.append({"run": i, "integral": int(use_i), "mass": p.m, "inertia": p.inertia, "cg_offset": p.cg_offset,
                     "wind": w.speed, "gust": w.gust_amp, **m})
    return rows


def run_monte_carlo(n):
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(one_flight, range(n), chunksize=4))
    rows = [r for pair in res for r in pair]
    summary = {}
    for flag, name in ((1, "PID (with integral)"), (0, "PD (no integral)")):
        sel = [r for r in rows if r["integral"] == flag]
        a = lambda k: np.array([r[k] for r in sel], dtype=float)
        ts = a("settling_time_s")
        summary[name] = {
            "flights": len(sel),
            "failure_rate_pct": float(100 * np.mean([r["failed"] for r in sel])),
            "steady_error_median_m": float(np.median(a("steady_error_m"))),
            "steady_error_p95_m": float(np.percentile(a("steady_error_m"), 95)),
            "overshoot_median_pct": float(np.median(a("overshoot_pct"))),
            "settling_median_s": float(np.median(ts[np.isfinite(ts)])) if np.isfinite(ts).any() else None,
            "max_tilt_p95_deg": float(np.percentile(a("max_tilt_deg"), 95)),
            "clipped_fraction_mean": float(a("clipped_fraction").mean()),
        }
    return rows, summary


# =====================================================================================================
# 6. Plots, self-tests, command line
# =====================================================================================================
def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink2, muted, grid = "#52514e", "#898781", "#e1e0d9"
    plt.rcParams.update({
        "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
        "axes.edgecolor": "#c3c2b7", "axes.labelcolor": ink2, "xtick.color": muted, "ytick.color": muted,
        "text.color": ink2, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
        "axes.grid": True, "grid.color": grid, "grid.linewidth": 0.8, "axes.axisbelow": True})
    return plt, {"a": "#2a78d6", "b": "#eb6834", "ink": "#0b0b0b", "muted": muted}


def _title(ax, text, c):
    ax.set_title(text, loc="left", fontsize=10.5, fontweight="bold", color=c["ink"], pad=8)


def plot_flight(rec, rec_pd, p, path):
    plt, c = _style()
    fig, ax = plt.subplots(2, 2, figsize=(10.5, 6.6))
    t = rec["t"]
    ax[0, 0].plot(t, rec["xr"], color=c["muted"], ls="--", lw=1.4, label="x reference")
    ax[0, 0].plot(t, rec["x"], color=c["a"], lw=2, label="x")
    ax[0, 0].plot(t, rec["zr"], color=c["muted"], ls=":", lw=1.4, label="z reference")
    ax[0, 0].plot(t, rec["z"], color=c["b"], lw=2, label="z")
    ax[0, 0].set_xlabel("Time (s)"); ax[0, 0].set_ylabel("Position (m)")
    ax[0, 0].legend(frameon=False, ncol=2, loc="lower right")
    _title(ax[0, 0], "Position tracking (step at t = 4 s, wind + gust)", c)
    ax[0, 1].plot(t, np.degrees(rec["th_cmd"]), color=c["muted"], ls="--", lw=1.4, label="commanded by position loop")
    ax[0, 1].plot(t, np.degrees(rec["th"]), color=c["a"], lw=2, label="actual")
    ax[0, 1].set_xlabel("Time (s)"); ax[0, 1].set_ylabel("Tilt (deg)")
    ax[0, 1].legend(frameon=False, loc="upper right")
    _title(ax[0, 1], "Cascade: attitude loop follows the outer loop", c)
    ax[1, 0].plot(t, rec["T"], color=c["a"], lw=1.8, label="thrust (N)")
    ax[1, 0].axhline(p.m * G, color=c["muted"], lw=1, ls="--")
    ax[1, 0].text(0.2, p.m * G + 0.4, "hover thrust", color=c["muted"], fontsize=8)
    ax2 = ax[1, 0].twinx()
    ax2.plot(t, rec["tau"], color=c["b"], lw=1.2, alpha=0.8)
    ax2.set_ylabel("Torque (N m)", color=c["b"]); ax2.grid(False)
    ax[1, 0].set_xlabel("Time (s)"); ax[1, 0].set_ylabel("Thrust (N)")
    _title(ax[1, 0], "Actuator commands (blue thrust, orange torque)", c)
    ax[1, 1].plot(rec_pd["x"], rec_pd["z"], color=c["b"], lw=2, label="PD only (no integral)")
    ax[1, 1].plot(rec["x"], rec["z"], color=c["a"], lw=2, label="PID (with integral)")
    ax[1, 1].plot([X_STEP], [Z_STEP], "o", color=c["muted"], ms=6)
    ax[1, 1].set_xlabel("x (m)"); ax[1, 1].set_ylabel("z (m)")
    ax[1, 1].legend(frameon=False, loc="lower right")
    _title(ax[1, 1], "Path to the target (dot) with wind", c)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def plot_bode(w, loops, mg, path):
    plt, c = _style()
    fig, ax = plt.subplots(2, 3, figsize=(12.5, 6.2), sharex=True)
    for j, (name, L) in enumerate(loops.items()):
        mag = 20 * np.log10(np.abs(L))
        ph = np.degrees(np.unwrap(np.angle(L)))
        while ph[0] > 0:
            ph -= 360.0
        ax[0, j].semilogx(w, mag, color=c["a"], lw=2)
        ax[0, j].axhline(0, color=c["muted"], lw=1, ls="--")
        ax[1, j].semilogx(w, ph, color=c["a"], lw=2)
        ax[1, j].axhline(-180, color=c["muted"], lw=1, ls="--")
        m = mg[name]
        if m["gain_crossover_rad_s"]:
            for a in ax[:, j]:
                a.axvline(m["gain_crossover_rad_s"], color=c["b"], lw=1, ls=":")
        _title(ax[0, j], f"{name}", c)
        txt = f"PM {m['phase_margin_deg']:.0f}°   crossover {m['gain_crossover_rad_s']:.1f} rad/s\npeak |S| {m['peak_sensitivity']:.2f}"
        ax[1, j].text(0.04, 0.86, txt, transform=ax[1, j].transAxes, fontsize=8.5, color=c["ink"])
        ax[1, j].set_xlabel("Frequency (rad/s)")
        ax[0, j].set_ylim(-60, 80)
    ax[0, 0].set_ylabel("Magnitude (dB)"); ax[1, 0].set_ylabel("Phase (deg)")
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def plot_mc(rows, path):
    plt, c = _style()
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.9))
    for flag, col, lab in ((0, c["b"], "PD (no integral)"), (1, c["a"], "PID (with integral)")):
        sel = [r for r in rows if r["integral"] == flag]
        a = lambda k: np.array([r[k] for r in sel], dtype=float)
        ax[0].scatter(a("wind"), a("steady_error_m"), s=14, color=col, alpha=0.8, label=lab, edgecolor="#fcfcfb", lw=0.5)
        ax[1].hist(a("overshoot_pct"), bins=16, color=col, alpha=0.65, edgecolor="#fcfcfb", label=lab)
        ax[2].scatter(a("wind"), a("max_tilt_deg"), s=14, color=col, alpha=0.8, label=lab, edgecolor="#fcfcfb", lw=0.5)
    ax[0].set_xlabel("Steady wind (m/s)"); ax[0].set_ylabel("Final position error (m)"); ax[0].set_ylim(bottom=0)
    ax[1].set_xlabel("x overshoot (%)"); ax[1].set_ylabel("Number of flights")
    ax[2].set_xlabel("Steady wind (m/s)"); ax[2].set_ylabel("Peak tilt (deg)")
    _title(ax[0], "Final position error (wind + CG-offset bias)", c); _title(ax[1], "Overshoot", c); _title(ax[2], "Peak tilt", c)
    ax[0].legend(frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


# ---------------------------------------------------------------------------------------- self-tests
def test_hover_is_an_equilibrium():
    p = Quad(drag=0.0)
    s = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, p.m * G, 0.0)
    for _ in range(1000):
        s = rk4(p, s, (p.m * G, 0.0), 0.0, 0.005)
    assert max(abs(v) for v in s[:6]) < 1e-9


def test_free_fall_matches_closed_form():
    p = Quad(drag=0.0)
    s = (0.0, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    for _ in range(400):                           # 2 s
        s = rk4(p, s, (0.0, 0.0), 0.0, 0.005)
    assert s[1] == pytest_approx(100.0 - 0.5 * G * 4.0)
    assert s[3] == pytest_approx(-G * 2.0)


def test_pure_torque_spin_up_matches_closed_form():
    p = Quad(drag=0.0)
    s = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01)
    for _ in range(100):                           # torque lag makes this approximate: tau(t) -> 0.01 after ~0.15 s
        s = rk4(p, s, (0.0, 0.01), 0.0, 0.005)
    expected = 0.5 * 0.01 / p.inertia * 0.5 ** 2
    assert s[4] == pytest_approx(expected, rel=1e-6)


def test_numerical_linearisation_matches_hand_derivation():
    p = Quad()
    A, B = linearise(p)
    A_hand = np.zeros((6, 6))
    A_hand[0, 2] = A_hand[1, 3] = A_hand[4, 5] = 1.0
    A_hand[2, 2] = A_hand[3, 3] = -p.drag / p.m
    A_hand[2, 4] = G                                # d(ax)/d(theta) = T0 cos(0)/m = g
    B_hand = np.zeros((6, 2))
    B_hand[3, 0] = 1.0 / p.m
    B_hand[5, 1] = 1.0 / p.inertia
    assert np.allclose(A, A_hand, atol=1e-5)
    assert np.allclose(B, B_hand, atol=1e-5)


def test_commands_respect_actuator_limits():
    ap = Autopilot(Quad(), Gains())
    t_cmd, tau_cmd, th_cmd = ap.update((0, 0, 0, 0, 0.5, 3.0), (50.0, 50.0), 0.005)
    assert 0.0 <= t_cmd <= Quad().t_max and abs(tau_cmd) <= Quad().torque_max
    assert abs(th_cmd) <= Gains().theta_max + 1e-12


def test_all_loops_stable_with_reasonable_margins():
    w = np.logspace(-2, 3, 4000)
    for name, L in loop_gains(Quad(), Quad(), Gains(), w).items():
        m = margins(w, L)
        assert m["phase_margin_deg"] > 40.0, name
        assert m["peak_sensitivity"] < 2.5, name


def test_nominal_flight_converges_without_wind():
    _, m = simulate(Quad(), noise=False)
    assert m["steady_error_m"] < 0.05 and not m["failed"]


def test_integral_action_removes_wind_offset():
    w = Wind(speed=3.0)
    _, with_i = simulate(Quad(), wind=w, noise=False, use_integral=True)
    _, without = simulate(Quad(), wind=w, noise=False, use_integral=False)
    assert with_i["steady_error_m"] < 0.04
    assert without["steady_error_m"] > 2.5 * with_i["steady_error_m"]   # PD alone leaves ~ drag force / kp offset


def test_runs_are_reproducible():
    a = simulate(Quad(), wind=Wind(2.0), seed=5)[1]["steady_error_m"]
    b = simulate(Quad(), wind=Wind(2.0), seed=5)[1]["steady_error_m"]
    assert a == b


def pytest_approx(v, rel=1e-9):
    class _A:
        def __eq__(self, other):
            return abs(other - v) <= max(rel * abs(v), 1e-9)
    return _A()


def run_selftests():
    tests = [(k, v) for k, v in globals().items() if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"  ok  {name}")
    print(f"{len(tests)} checks passed")


# ---------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=100, help="Monte Carlo flights per mode")
    ap.add_argument("--skip-mc", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        run_selftests()
        return
    OUT.mkdir(exist_ok=True)
    p, nominal, gains = Quad(), Quad(), Gains()

    wind = Wind(speed=2.0, gust_amp=1.5, gust_start=7.0)
    rec, m_pid = simulate(p, nominal, gains, wind, use_integral=True, seed=1)
    rec_pd, m_pd = simulate(p, nominal, gains, wind, use_integral=False, seed=1)
    plot_flight(rec, rec_pd, p, OUT / "01_flight.png")
    print("Demo flight (2 m/s wind, 1.5 m/s gust):")
    for name, m in (("PID", m_pid), ("PD ", m_pd)):
        print(f"  {name} steady err {m['steady_error_m']*100:5.1f} cm  overshoot {m['overshoot_pct']:4.1f}%  "
              f"settle {m['settling_time_s']:.2f} s  peak tilt {m['max_tilt_deg']:.1f} deg")

    w = np.logspace(-2, 3, 4000)
    loops = loop_gains(p, nominal, gains, w)
    mg = {name: margins(w, L) for name, L in loops.items()}
    plot_bode(w, loops, mg, OUT / "02_bode_margins.png")
    print("Linearised loop margins at hover:")
    for name, m in mg.items():
        print(f"  {name:18s} crossover {m['gain_crossover_rad_s']:5.2f} rad/s  PM {m['phase_margin_deg']:5.1f} deg  "
              f"delay margin {m['delay_margin_ms']:6.0f} ms  peak |S| {m['peak_sensitivity']:.2f}  "
              f"GM up {m['gain_margin_up_db']}  GM down {m['gain_margin_down_db']}")

    results = {"demo_pid": m_pid, "demo_pd": m_pd, "margins": mg}
    if not args.skip_mc:
        rows, summary = run_monte_carlo(args.n)
        plot_mc(rows, OUT / "03_monte_carlo.png")
        results["monte_carlo"] = summary
        print(f"Monte Carlo ({args.n} paired flights):")
        for name, d in summary.items():
            print(f"  {name}: {json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()})}")
    (OUT / "results.json").write_text(json.dumps(results, indent=2, default=lambda o: None))


if __name__ == "__main__":
    main()
