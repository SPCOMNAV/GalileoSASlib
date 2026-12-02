"""
utils/troposphere.py
--------------------
Tropospheric delay for Galileo processing: Saastamoinen zenith delays mapped
with the Niell Mapping Function (NMF) — the classic standard for GNSS — plus
optional real-time weather assistance.

Chain (best available first, mirrors the ionosphere-chain philosophy):
    1. weather-assisted Saastamoinen+Niell  (real P/T/RH from open-meteo when
       the receiver position is known and there is Internet)
    2. standard-atmosphere Saastamoinen+Niell (no network needed)
    3. legacy Goad&Goodman (kept in Module_PVTComputation for compatibility)

Physical note: the troposphere is NON-dispersive — E1 and E6 suffer the SAME
delay, so it cancels in the E1↔E6 authentication difference. Its consumers are
the PVT (absolute pseudoranges) and the authenticated-timing path.

References:
  Saastamoinen (1972), "Atmospheric correction for the troposphere and
  stratosphere in radio ranging of satellites" (the model used by the
  NAVICON26 SAS-timing paper).
  Niell (1996), "Global mapping functions for the atmosphere delay at radio
  wavelengths", JGR 101(B2) — NMF coefficient tables.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Optional

# ── Standard atmosphere (ISA) at ellipsoidal height h [m] ────────────────────

def standard_atmosphere(h_m: float) -> Dict[str, float]:
    """Pressure [hPa], temperature [K] and relative humidity [%] at height."""
    h = max(-500.0, min(float(h_m), 11000.0))
    pressure = 1013.25 * (1.0 - 2.2557e-5 * h) ** 5.2568
    temperature = 288.15 - 6.5e-3 * h
    return {"pressure_hpa": pressure, "temperature_k": temperature,
            "humidity_pct": 50.0, "source": "standard_atmosphere"}


def _water_vapor_pressure_hpa(temperature_k: float, humidity_pct: float) -> float:
    """Magnus formula over water."""
    t_c = temperature_k - 273.15
    saturation = 6.108 * math.exp(17.27 * t_c / (t_c + 237.3))
    return max(0.0, humidity_pct) / 100.0 * saturation


# ── Saastamoinen zenith delays ───────────────────────────────────────────────

def saastamoinen_zenith(lat_deg: float, h_m: float,
                        pressure_hpa: float, temperature_k: float,
                        humidity_pct: float) -> Dict[str, float]:
    """Zenith hydrostatic + wet delay [m] (Saastamoinen 1972)."""
    phi = math.radians(lat_deg)
    zhd = (0.0022768 * pressure_hpa
           / (1.0 - 0.00266 * math.cos(2.0 * phi) - 0.28e-6 * h_m))
    e_hpa = _water_vapor_pressure_hpa(temperature_k, humidity_pct)
    zwd = 0.0022768 * (1255.0 / temperature_k + 0.05) * e_hpa
    return {"zhd_m": zhd, "zwd_m": zwd}


# ── Niell Mapping Function (NMF) ─────────────────────────────────────────────
# Coefficient tables at latitudes 15..75° (Niell 1996, Table 3/4).

_NMF_LATS = (15.0, 30.0, 45.0, 60.0, 75.0)

_HYD_A_AVG = (1.2769934e-3, 1.2683230e-3, 1.2465397e-3, 1.2196049e-3, 1.2045996e-3)
_HYD_B_AVG = (2.9153695e-3, 2.9152299e-3, 2.9288445e-3, 2.9022565e-3, 2.9024912e-3)
_HYD_C_AVG = (62.610505e-3, 62.837393e-3, 63.721774e-3, 63.824265e-3, 64.258455e-3)
_HYD_A_AMP = (0.0, 1.2709626e-5, 2.6523662e-5, 3.4000452e-5, 4.1202191e-5)
_HYD_B_AMP = (0.0, 2.1414979e-5, 3.0160779e-5, 7.2562722e-5, 11.723375e-5)
_HYD_C_AMP = (0.0, 9.0128400e-5, 4.3497037e-5, 84.795348e-5, 170.37206e-5)
_HT_A, _HT_B, _HT_C = 2.53e-5, 5.49e-3, 1.14e-3   # height correction

_WET_A = (5.8021897e-4, 5.6794847e-4, 5.8118019e-4, 5.9727542e-4, 6.1641693e-4)
_WET_B = (1.4275268e-3, 1.5138625e-3, 1.4572752e-3, 1.5007428e-3, 1.7599082e-3)
_WET_C = (4.3472961e-2, 4.6729510e-2, 4.3908931e-2, 4.4626982e-2, 5.4736038e-2)


def _interp_lat(table, lat_abs: float) -> float:
    if lat_abs <= _NMF_LATS[0]:
        return table[0]
    if lat_abs >= _NMF_LATS[-1]:
        return table[-1]
    for k in range(len(_NMF_LATS) - 1):
        lo, hi = _NMF_LATS[k], _NMF_LATS[k + 1]
        if lo <= lat_abs <= hi:
            w = (lat_abs - lo) / (hi - lo)
            return table[k] * (1 - w) + table[k + 1] * w
    return table[-1]


def _nmf_continued_fraction(sin_el: float, a: float, b: float, c: float) -> float:
    num = 1.0 + a / (1.0 + b / (1.0 + c))
    den = sin_el + a / (sin_el + b / (sin_el + c))
    return num / den


def niell_mapping(el_deg: float, lat_deg: float, h_m: float,
                  doy: float) -> Dict[str, float]:
    """Hydrostatic + wet Niell mapping factors at elevation el_deg."""
    el = max(float(el_deg), 2.0)   # NMF diverges below ~2°
    sin_el = math.sin(math.radians(el))
    lat_abs = abs(float(lat_deg))

    # Seasonal term: DoY 28 phase; southern hemisphere shifted half a year.
    phase_doy = doy - 28.0 + (182.625 if lat_deg < 0 else 0.0)
    season = math.cos(2.0 * math.pi * phase_doy / 365.25)

    a_h = _interp_lat(_HYD_A_AVG, lat_abs) - _interp_lat(_HYD_A_AMP, lat_abs) * season
    b_h = _interp_lat(_HYD_B_AVG, lat_abs) - _interp_lat(_HYD_B_AMP, lat_abs) * season
    c_h = _interp_lat(_HYD_C_AVG, lat_abs) - _interp_lat(_HYD_C_AMP, lat_abs) * season
    m_hyd = _nmf_continued_fraction(sin_el, a_h, b_h, c_h)
    # Height correction (hydrostatic only)
    m_hyd += ((1.0 / sin_el)
              - _nmf_continued_fraction(sin_el, _HT_A, _HT_B, _HT_C)) * (h_m / 1000.0)

    m_wet = _nmf_continued_fraction(
        sin_el,
        _interp_lat(_WET_A, lat_abs),
        _interp_lat(_WET_B, lat_abs),
        _interp_lat(_WET_C, lat_abs))
    return {"m_hyd": m_hyd, "m_wet": m_wet}


# ── Real-time weather (open-meteo, keyless) ──────────────────────────────────

def fetch_weather(lat_deg: float, lon_deg: float,
                  logger: Optional[Callable[[str], None]] = None,
                  ) -> Optional[Dict[str, float]]:
    """Current surface P/T/RH at the receiver from open-meteo. None on any
    failure — callers fall back to the standard atmosphere."""
    try:
        import requests
        from utils.site import http_timeout
        resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={"latitude": f"{lat_deg:.4f}", "longitude": f"{lon_deg:.4f}",
                    "current": "surface_pressure,temperature_2m,relative_humidity_2m"},
            timeout=http_timeout(read=15))
        resp.raise_for_status()
        cur = resp.json().get("current") or {}
        out = {"pressure_hpa": float(cur["surface_pressure"]),
               "temperature_k": float(cur["temperature_2m"]) + 273.15,
               "humidity_pct": float(cur["relative_humidity_2m"]),
               "source": "open-meteo"}
        if logger:
            logger(f"Weather (open-meteo): P={out['pressure_hpa']:.1f} hPa, "
                   f"T={out['temperature_k'] - 273.15:.1f} °C, "
                   f"RH={out['humidity_pct']:.0f}%")
        return out
    except Exception as exc:
        if logger:
            logger(f"Weather fetch failed ({exc.__class__.__name__}) — using "
                   "standard atmosphere")
        return None


# ── Main entry ───────────────────────────────────────────────────────────────

def tropo_delay_m(el_deg: float, lat_deg: float, h_m: float, doy: float,
                  met: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Slant tropospheric delay [m]: Saastamoinen zenith × Niell mapping.

    ``met`` is an optional {pressure_hpa, temperature_k, humidity_pct} dict
    (e.g. from fetch_weather); falls back to the standard atmosphere at the
    receiver height. Never raises for reasonable inputs.
    """
    if met is None:
        met = standard_atmosphere(h_m)
    zen = saastamoinen_zenith(lat_deg, h_m, met["pressure_hpa"],
                              met["temperature_k"], met["humidity_pct"])
    mf = niell_mapping(el_deg, lat_deg, h_m, doy)
    slant = zen["zhd_m"] * mf["m_hyd"] + zen["zwd_m"] * mf["m_wet"]
    return {
        "tropo_m": slant,
        "zhd_m": zen["zhd_m"], "zwd_m": zen["zwd_m"],
        "m_hyd": mf["m_hyd"], "m_wet": mf["m_wet"],
        "met_source": met.get("source", "custom"),
    }


__all__ = [
    "standard_atmosphere",
    "saastamoinen_zenith",
    "niell_mapping",
    "fetch_weather",
    "tropo_delay_m",
]
