"""
utils/apl.py
------------
Authentication Protection Level (APL) for the snapshot PVT, following the
formulation of M. A. Ramírez Anaya, "Definición y modelado del Authentication
Protection Level (APL) en sistemas GNSS con mecanismos de detección de
spoofing y jamming" (Master's thesis, Universitat Oberta de Catalunya, Jan. 2026), particularised
to the Galileo SAS case (its chapter 4.5-4.6 and 6.3).

Per epoch (one snapshot):

    R      = diag(σ_i²)                       measurement covariance (3.3)
    P_x    = (Hᵀ R⁻¹ H)⁻¹                     WLS position covariance (3.5)
    APL_H  = K · sqrt(λ_max(P_H))             horizontal PL, P_H = P_x[E,N] (3.7)
    APL_V  = K · sqrt(P_UU)                   vertical PL (3.9)
    K      = Φ⁻¹(1 − P_fa)                    resilience factor (3.8)

SAS contribution (E1 nominal solution vs E6 solution):

    P_Δx     = P_x,E1 + P_x,E6                (4.36)
    PL_SAS,H = K · sqrt(λ_max(P_Δx,H))        (4.37)
    d_SAS    = x_E6 − x_E1  → d_H, d_V        (4.40-4.42)
    APL_SAS  = PL_SAS + d_SAS                 (4.43-4.44)
    AUTH    ⇔ d_SAS,H < PL_SAS,H              (4.35, 4.39) — margin m_H > 0

Per-satellite pseudorange sigma budget (4.34 / Cuadro 8.1 / eq. 6.1):

    σ_i² = σ_noise² + σ_iono² + (σ_mp · w(e))² + σ_BGD² + σ_HWB²
    w(e) = 1 / max(sin e, sin e_min)

H is built in the local ENU frame at the solution (rows
[−cos e·sin a, −cos e·cos a, −sin e, 1]) so the horizontal/vertical split of
P_x is direct. Everything here is pure numpy — no I/O, no config reading.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

# Galileo carriers — the ionospheric delay scales with 1/f², so an E1 iono
# sigma maps to E6 through this ratio.
_F_E1_HZ = 1575.42e6
_F_E6_HZ = 1278.75e6
IONO_E6_OVER_E1 = (_F_E1_HZ / _F_E6_HZ) ** 2   # ≈ 1.518

# Nominal budget ([Ramírez 2026] Table 8.1 = SAS paper Table 1). Same keys as the
# SatelliteAuthenticator block config so the two stay in sync.
DEFAULT_SIGMA_BUDGET: Dict[str, float] = {
    "sigma_noise_e1_m": 0.4,
    "sigma_noise_e6_m": 2.5,
    "sigma_iono_e1_m": 3.5,
    "sigma_mp_e1_m": 3.0,
    "sigma_mp_e6_m": 0.6,
    "sigma_bgd_m": 0.0,
    "sigma_hwbrx_m": 0.0,
}


# ── Resilience factor ────────────────────────────────────────────────────────

def resilience_factor(pfa: float) -> float:
    """K = Φ⁻¹(1 − P_fa) (eq. 3.8). P_fa is clamped to (0, 0.5)."""
    p = min(max(float(pfa), 1e-12), 0.5)
    return float(NormalDist().inv_cdf(1.0 - p))


# ── Per-satellite sigma budget ───────────────────────────────────────────────

def elevation_weight(el_deg: float, el_min_deg: float = 10.0) -> float:
    """w(e) = 1 / max(sin e, sin e_min) (eq. 4.29 / 6.1)."""
    s = max(math.sin(math.radians(el_deg)), math.sin(math.radians(el_min_deg)))
    return 1.0 / s


def pseudorange_sigma(
    el_deg: float,
    band: str,
    budget: Optional[Dict[str, float]] = None,
    el_min_deg: float = 10.0,
) -> float:
    """Combined pseudorange sigma [m] for one satellite in ``band`` ("E1"|"E6").

    E1: noise + iono + mp(e) + HWB.  E6: noise + iono·(f1/f6)² + mp(e) + BGD
    + HWB.  Returns sqrt of the quadratic sum (eq. 3.2 with unit weights).
    """
    b = dict(DEFAULT_SIGMA_BUDGET)
    b.update({k: float(v) for k, v in (budget or {}).items() if v is not None})
    w = elevation_weight(el_deg, el_min_deg)
    if band.upper().startswith("E1"):
        terms = [b["sigma_noise_e1_m"], b["sigma_iono_e1_m"],
                 b["sigma_mp_e1_m"] * w, b["sigma_hwbrx_m"]]
    else:
        terms = [b["sigma_noise_e6_m"], b["sigma_iono_e1_m"] * IONO_E6_OVER_E1,
                 b["sigma_mp_e6_m"] * w, b["sigma_bgd_m"], b["sigma_hwbrx_m"]]
    return float(math.sqrt(sum(t * t for t in terms)))


def sigma_breakdown(
    el_deg: float,
    band: str,
    budget: Optional[Dict[str, float]] = None,
    el_min_deg: float = 10.0,
) -> Dict[str, float]:
    """Same as :func:`pseudorange_sigma` but returning every term (for the
    apl_sigmas-style table of [Ramírez 2026], section 6.2.2)."""
    b = dict(DEFAULT_SIGMA_BUDGET)
    b.update({k: float(v) for k, v in (budget or {}).items() if v is not None})
    w = elevation_weight(el_deg, el_min_deg)
    e1 = band.upper().startswith("E1")
    out = {
        "sigma_noise_m": b["sigma_noise_e1_m"] if e1 else b["sigma_noise_e6_m"],
        "sigma_iono_m": b["sigma_iono_e1_m"] * (1.0 if e1 else IONO_E6_OVER_E1),
        "sigma_mp_m": (b["sigma_mp_e1_m"] if e1 else b["sigma_mp_e6_m"]) * w,
        "sigma_bgd_m": 0.0 if e1 else b["sigma_bgd_m"],
        "sigma_hwb_m": b["sigma_hwbrx_m"],
    }
    out["sigma_total_m"] = math.sqrt(sum(v * v for v in out.values()))
    return out


# ── Geometry and WLS covariance ──────────────────────────────────────────────

def enu_geometry_matrix(el_deg: Sequence[float], az_deg: Sequence[float]) -> np.ndarray:
    """n×4 geometry matrix in ENU: rows [−cos e sin a, −cos e cos a, −sin e, 1]."""
    el = np.radians(np.asarray(el_deg, dtype=float))
    az = np.radians(np.asarray(az_deg, dtype=float))
    return np.column_stack([
        -np.cos(el) * np.sin(az),
        -np.cos(el) * np.cos(az),
        -np.sin(el),
        np.ones_like(el),
    ])


def wls_position_covariance(H: np.ndarray, sigmas_m: Sequence[float]) -> np.ndarray:
    """P_x = (Hᵀ R⁻¹ H)⁻¹ with R = diag(σ_i²) (eq. 3.5). 4×4 [m²] (E,N,U,cdt)."""
    H = np.asarray(H, dtype=float)
    s2 = np.asarray(sigmas_m, dtype=float) ** 2
    if H.shape[0] < H.shape[1]:
        raise ValueError(f"WLS needs ≥{H.shape[1]} measurements, got {H.shape[0]}")
    W = np.diag(1.0 / s2)
    return np.linalg.inv(H.T @ W @ H)


def apl_horizontal_from_cov(P: np.ndarray, K: float) -> float:
    """APL_H = K·sqrt(λ_max(P_H)), P_H the E/N 2×2 block (eq. 3.7)."""
    ph = np.asarray(P, dtype=float)[:2, :2]
    lam = float(np.max(np.linalg.eigvalsh(0.5 * (ph + ph.T))))
    return float(K) * math.sqrt(max(lam, 0.0))


def apl_vertical_from_cov(P: np.ndarray, K: float) -> float:
    """APL_V = K·sqrt(P_UU) (eq. 3.9)."""
    return float(K) * math.sqrt(max(float(np.asarray(P)[2, 2]), 0.0))


# ── Frames ───────────────────────────────────────────────────────────────────

def ecef_delta_to_enu(d_xyz: Sequence[float], lat_deg: float, lon_deg: float) -> np.ndarray:
    """Rotate an ECEF displacement into ENU at (lat, lon)."""
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    R = np.array([
        [-math.sin(lon), math.cos(lon), 0.0],
        [-math.sin(lat) * math.cos(lon), -math.sin(lat) * math.sin(lon), math.cos(lat)],
        [math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)],
    ])
    return R @ np.asarray(d_xyz, dtype=float)


# ── Full SAS-APL evaluation for one epoch ────────────────────────────────────

def compute_sas_apl(
    e1_el_deg: Sequence[float], e1_az_deg: Sequence[float],
    e6_el_deg: Optional[Sequence[float]], e6_az_deg: Optional[Sequence[float]],
    x_e1_xyz: Sequence[float],
    x_e6_xyz: Optional[Sequence[float]],
    lat_deg: float, lon_deg: float,
    pfa: float = 1e-3,
    sigma_budget: Optional[Dict[str, float]] = None,
    el_min_deg: float = 10.0,
) -> Dict[str, Any]:
    """Evaluate the APL of the E1 solution and, when an E6 solution exists,
    the SAS protection level, bias and authentication verdict.

    Returns a flat dict (all lengths in metres):
        K, apl_h_wls_m, apl_v_wls_m                    — E1 WLS PL (3.7/3.9)
        e6_available, apl_h_wls_e6_m, apl_v_wls_e6_m   — E6 WLS PL
        pl_sas_h_m, pl_sas_v_m                         — (4.37/4.38)
        d_sas_enu_m, d_sas_h_m, d_sas_v_m              — (4.40-4.42)
        apl_sas_h_m, apl_sas_v_m                       — (4.43/4.44)
        margin_h_m, position_authenticated             — m_H = PL_SAS,H − d_H
        apl_h_m, apl_v_m                               — what to draw/report:
                                                         APL_SAS when E6 exists,
                                                         else the E1 WLS PL
        sigmas_e1_m, sigmas_e6_m                       — per-satellite σ used
    """
    K = resilience_factor(pfa)
    n1 = len(e1_el_deg)
    sig1 = [pseudorange_sigma(e, "E1", sigma_budget, el_min_deg) for e in e1_el_deg]
    H1 = enu_geometry_matrix(e1_el_deg, e1_az_deg)
    P1 = wls_position_covariance(H1, sig1)
    out: Dict[str, Any] = {
        "K": K, "pfa": float(pfa), "el_min_deg": float(el_min_deg),
        "n_e1": n1,
        "apl_h_wls_m": apl_horizontal_from_cov(P1, K),
        "apl_v_wls_m": apl_vertical_from_cov(P1, K),
        "sigmas_e1_m": sig1,
        "e6_available": False,
        "n_e6": 0,
        "apl_h_wls_e6_m": None, "apl_v_wls_e6_m": None,
        "pl_sas_h_m": None, "pl_sas_v_m": None,
        "d_sas_enu_m": None, "d_sas_h_m": None, "d_sas_v_m": None,
        "apl_sas_h_m": None, "apl_sas_v_m": None,
        "margin_h_m": None, "position_authenticated": None,
        "sigmas_e6_m": None,
    }

    have_e6 = (x_e6_xyz is not None and e6_el_deg is not None and e6_az_deg is not None
               and len(e6_el_deg) >= 4)
    if not have_e6:
        out["apl_h_m"] = out["apl_h_wls_m"]
        out["apl_v_m"] = out["apl_v_wls_m"]
        out["apl_source"] = "E1_WLS"
        return out

    sig6 = [pseudorange_sigma(e, "E6", sigma_budget, el_min_deg) for e in e6_el_deg]
    H6 = enu_geometry_matrix(e6_el_deg, e6_az_deg)
    P6 = wls_position_covariance(H6, sig6)
    P_dx = P1 + P6                                             # (4.36)
    pl_h = apl_horizontal_from_cov(P_dx, K)                    # (4.37)
    pl_v = apl_vertical_from_cov(P_dx, K)                      # (4.38)
    d_enu = ecef_delta_to_enu(
        np.asarray(x_e6_xyz, dtype=float) - np.asarray(x_e1_xyz, dtype=float),
        lat_deg, lon_deg)                                      # (4.40)
    d_h = float(math.hypot(d_enu[0], d_enu[1]))                # (4.41)
    d_v = float(abs(d_enu[2]))                                 # (4.42)
    out.update({
        "e6_available": True,
        "n_e6": len(e6_el_deg),
        "sigmas_e6_m": sig6,
        "apl_h_wls_e6_m": apl_horizontal_from_cov(P6, K),
        "apl_v_wls_e6_m": apl_vertical_from_cov(P6, K),
        "pl_sas_h_m": pl_h, "pl_sas_v_m": pl_v,
        "d_sas_enu_m": d_enu.tolist(), "d_sas_h_m": d_h, "d_sas_v_m": d_v,
        "apl_sas_h_m": pl_h + d_h, "apl_sas_v_m": pl_v + d_v,   # (4.43/4.44)
        "margin_h_m": pl_h - d_h,
        "position_authenticated": bool(d_h < pl_h),            # (4.35/4.39)
        "apl_h_m": pl_h + d_h, "apl_v_m": pl_v + d_v,
        "apl_source": "SAS",
    })
    return out


# ── Map helper ───────────────────────────────────────────────────────────────

def geodesic_circle(lat_deg: float, lon_deg: float, radius_m: float,
                    n: int = 72) -> Dict[str, List[float]]:
    """Closed lat/lon polygon approximating a circle of ``radius_m`` (small-
    circle, flat-Earth around the centre — fine for the tens-to-hundreds of
    metres an APL spans)."""
    m_per_deg_lat = 111132.954 - 559.822 * math.cos(2 * math.radians(lat_deg))
    m_per_deg_lon = 111412.84 * math.cos(math.radians(lat_deg)) \
        - 93.5 * math.cos(3 * math.radians(lat_deg))
    lats, lons = [], []
    for k in range(n + 1):
        th = 2.0 * math.pi * k / n
        lats.append(lat_deg + radius_m * math.cos(th) / m_per_deg_lat)
        lons.append(lon_deg + radius_m * math.sin(th) / m_per_deg_lon)
    return {"lat": lats, "lon": lons}
