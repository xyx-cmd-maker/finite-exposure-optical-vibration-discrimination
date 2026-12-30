#!/usr/bin/env python3
"""Analytic half-window moments and four-window Poisson-image calculations.

The module implements the analytical optical moments, the fixed two-bucket
readout construction, and the derived Fisher, affinity, and distance metrics
used in the accompanying article.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import mpmath as mp
import numpy as np

mp.mp.dps = 66
D = mp.mpf
PI = mp.pi

K = PI / 8
P_NUM = 2938545103974309
P_DEN = 1 << 50
P = D(P_NUM) / P_DEN
Q = K * P

J0_HALF = mp.besselj(0, D("0.5"))
J1_HALF = mp.besselj(1, D("0.5"))
ETA = J0_HALF * J0_HALF + 2 * J1_HALF * J1_HALF
F = 2 * J0_HALF * J1_HALF * mp.sinc(K / 2)  # mpmath sinc is sin(x)/x
C = J1_HALF * J1_HALF * mp.sinc(K)
C_STAR = mp.cos(D("2.66") * PI / 256 + D("0.05"))
M_AFF = D(200)


def s(x: Any, digits: int = 50) -> str:
    """Stable string for an mp number."""
    return mp.nstr(x, digits)


@lru_cache(maxsize=None)
def half_moments(x: Any, phi: Any) -> tuple:
    """Complex half-window moments and derivatives under the direct integral.

    Window j starts at 2*pi*j*5/4 + phi = pi*j*5/2 + phi.
    Rows are j=0..3, columns are m=1,2, and entries are
    (average g, average dg/dx, endpoint average dg/dphi) with
    g(u) = exp(-i*m*x*cos(u)).
    """

    def one(j: int, m: int):
        start = PI * j * 5 / 2 + phi
        g = lambda u: mp.exp(-1j * m * x * mp.cos(u))
        avg = lambda f: mp.quad(f, [start, start + PI]) / PI
        return (
            avg(g),
            avg(lambda u: -1j * m * mp.cos(u) * g(u)),
            (g(start + PI) - g(start)) / PI,
        )

    return tuple(tuple(one(j, m) for m in (1, 2)) for j in range(4))


@lru_cache(maxsize=None)
def image(c: Any, psi: Any, x: Any, phi: Any, B: int, S: int) -> tuple:
    """Unit-incident mean in the 32 fixed bins: 16 pixels x (bin1, bin2).

    Each entry is (mean, d/dc, d/dpsi, d/dx, d/dphi).  B=0 is alpha, B=1 beta.
    The derivative order is (c, psi, x, phi), and I[3,3] is I_phi_phi.
    """
    z = half_moments(x, phi)
    rows = []
    for p in range(16):
        y = K * p + psi
        r = mp.exp(1j * y)
        q2 = mp.exp(2j * y)
        pix = []
        for j in range(4):
            (u, ux, up), (v, vx, vp) = z[j]
            mean = ETA + 2 * mp.re(F * c * r * u + C * q2 * v)
            dc = 2 * F * mp.re(r * u)
            dpsi = -2 * mp.im(F * c * r * u + 2 * C * q2 * v)
            dphi = 2 * mp.re(F * c * r * up + C * q2 * vp)
            dx = 2 * mp.re(F * c * r * ux + C * q2 * vx)
            # Direction order used for the reported Fisher entries:
            # (c, psi, x, phi).  I[3,3] is therefore I_phi_phi.
            pix.append((mean, dc, dpsi, dx, dphi))
        tau = S * (-1 if (p * B) % 2 else 1)
        pairs = [(0, 1), (2, 3)] if tau == 1 else [(1, 2), (3, 0)]
        for i, j in pairs:
            rows.append(tuple((a + b) / 64 for a, b in zip(pix[i], pix[j])))
    return tuple(rows)


def metrics_pair(left: tuple, right: tuple, B: int, S: int, M: Any = M_AFF) -> dict[str, Any]:
    """Unit-incident Fisher, mean V, directed KL, affinity, and sqrt-distance z."""
    u = image(*left, B, S)
    v = image(*right, B, S)
    I = mp.zeros(4)
    for t in v:
        g = mp.matrix(t[1:])
        I += g * g.T / t[0]
    kf = sum(a[0] * mp.log(a[0] / b[0]) + b[0] - a[0] for a, b in zip(u, v))
    kr = sum(b[0] * mp.log(b[0] / a[0]) + a[0] - b[0] for a, b in zip(u, v))
    V = 16 * sum((a[0] - b[0]) ** 2 for a, b in zip(v[::2], v[1::2]))
    z = sum((mp.sqrt(a[0]) - mp.sqrt(b[0])) ** 2 for a, b in zip(u, v)) / 2
    rho = mp.exp(-M * z)
    return {"I": I, "V": V, "Kf": kf, "Kr": kr, "z": z, "rho": rho}


def joint_from_signs(plus: dict[str, Any], minus: dict[str, Any]) -> dict[str, Any]:
    """Average I, V and KL under a fair public sign; average the two exponentials."""
    I = (plus["I"] + minus["I"]) / 2
    return {
        "I": I,
        "V_mean": (plus["V"] + minus["V"]) / 2,
        "Kf_mean": (plus["Kf"] + minus["Kf"]) / 2,
        "Kr_mean": (plus["Kr"] + minus["Kr"]) / 2,
        "rho_joint": (plus["rho"] + minus["rho"]) / 2,
        "z_by_sign": (plus["z"], minus["z"]),
        "rho_by_sign": (plus["rho"], minus["rho"]),
    }


def matrix_abs_max(A: Any) -> Any:
    return max(abs(A[i, j]) for i in range(4) for j in range(4))


@lru_cache(maxsize=None)
def L_m(m: int, arg: Any) -> Any:
    """Incomplete Bessel moment L_m(s)=2/pi int_0^asin(s) sin(m q cos t) dt."""
    if arg == 0:
        return mp.mpf("0")
    return 2 / PI * mp.quad(lambda t: mp.sin(m * Q * mp.cos(t)), [0, mp.asin(arg)])


@lru_cache(maxsize=None)
def T_m(m: int, tau: int, phi: Any) -> Any:
    return L_m(m, mp.sin(phi)) + tau * L_m(m, mp.cos(phi))


def baseline_static(p: int) -> Any:
    """Static x=0, c=1, psi=0 normalized pixel intensity X_1(kp)."""
    y = K * p
    return ETA + 2 * F * mp.cos(y) + 2 * C * mp.cos(2 * y)


def analytic_bucket_contrast(phi: Any, B: int, S: int) -> list[dict[str, Any]]:
    """D_p^plot=16(m_p1-m_p2)=-tau_p h_{tau_p}, at c=psi-independent x=q, psi=0."""
    r1 = mp.besselj(0, Q)
    r2 = mp.besselj(0, 2 * Q)
    out = []
    for p in range(16):
        y = K * p
        tau = S * (-1 if (p * B) % 2 else 1)
        t1 = T_m(1, tau, phi)
        t2 = T_m(2, tau, phi)
        h = F * t1 * mp.sin(y) + C * t2 * mp.sin(2 * y)  # c1=1
        bp = ETA + 2 * F * r1 * mp.cos(y) + 2 * C * r2 * mp.cos(2 * y)
        Dplot = -tau * h
        zero = (p in (0, 8)) or (tau == -1 and phi == PI / 4) or (tau == 1 and phi == 3 * PI / 4)
        # Unit means under the fixed first/second bucket names.
        m1 = (bp - tau * h) / 32
        m2 = (bp + tau * h) / 32
        out.append(
            {
                "p": p,
                "tau": tau,
                "T1": t1,
                "T2": t2,
                "h": h,
                "b": bp,
                "m1": m1,
                "m2": m2,
                "Dplot": Dplot,
                "analytic_zero": bool(zero),
            }
        )
    return out


def direct_bucket_contrast(phi: Any, B: int, S: int) -> list[Any]:
    """Independent route: 16*(m1-m2) from four direct complex half-window integrals."""
    ret = image(D(1), D(0), Q, phi, B, S)
    return [16 * (ret[2 * p][0] - ret[2 * p + 1][0]) for p in range(16)]


def temporal_grid(n_intervals: int = 360, order: int = 64) -> dict[str, Any]:
    """Dense quadrature for the analytic temporal-response panel.

    The high-precision mpmath reference is checked at every 15 degrees.
    """
    nodes, weights = np.polynomial.legendre.leggauss(order)
    qf = float(Q)

    def L_np(m: int, arg: np.ndarray) -> np.ndarray:
        theta = np.arcsin(np.clip(arg, -1.0, 1.0))
        t = 0.5 * theta[:, None] * (nodes[None, :] + 1)
        integ = 0.5 * theta * (np.sum(weights[None, :] * np.sin(m * qf * np.cos(t)), axis=1))
        return (2.0 / np.pi) * integ

    phis = np.linspace(0.0, np.pi, n_intervals + 1)
    u = L_np(1, np.sin(phis))
    v = L_np(1, np.cos(phis))
    Tp, Tm = u + v, u - v
    err = mp.mpf("0")
    for i in range(0, n_intervals + 1, 15):
        ph = PI * i / n_intervals
        err = max(
            err,
            abs(D(float(Tp[i])) - T_m(1, 1, ph)),
            abs(D(float(Tm[i])) - T_m(1, -1, ph)),
        )
    return {
        "phi": phis,
        "Tplus": Tp,
        "Tminus": Tm,
        "max_abs_error_Tplus_vs_mp": float(abs(D(float(0.0)) + max(
            abs(D(float(Tp[i])) - T_m(1, 1, PI * i / n_intervals))
            for i in range(0, n_intervals + 1, 15)
        ))),
        "max_abs_error_Tminus_vs_mp": float(max(
            abs(D(float(Tm[i])) - T_m(1, -1, PI * i / n_intervals))
            for i in range(0, n_intervals + 1, 15)
        )),
        "intervals": n_intervals,
        "nodes": order,
    }


def soft_witness() -> dict[str, Any]:
    """Illustrative allowed soft routing with S1 zero and nonzero second harmonic."""

    def Lsoft(m: int, y: Any) -> Any:
        return 2 / PI * mp.quad(lambda t: mp.sin(m * Q * mp.cos(t)), [0, mp.asin(y)])

    def Sval(m: int, ph: Any) -> Any:
        return Lsoft(m, mp.sin(ph)) + Lsoft(m, mp.cos(ph)) / 2

    ph = mp.findroot(lambda x: Sval(1, x), (-PI / 4, D(0)))
    S1 = Sval(1, ph)
    S2 = Sval(2, ph)
    return {
        "beta": [1, "1/2", 0, 0],
        "phi_rad": ph,
        "S1": S1,
        "S2": S2,
        "C_times_S2": C * S2,
        "abs_S1_lt_1e-40": bool(abs(S1) < D("1e-40")),
        "S2_positive": bool(S2 > 0),
    }
