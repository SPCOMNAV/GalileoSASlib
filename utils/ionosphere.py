#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ionospheric slant-delay estimation for the Galileo SAS authenticator.

Galileo broadcasts the three NeQuick-G "effective ionisation level" coefficients
(ai0, ai1, ai2) in the I/NAV message; they appear in a RINEX navigation header as

    GAL    1.2050E+02  5.6641E-01  2.2064E-02  0.0000E+00   IONOSPHERIC CORR
            └ ai0(sfu)  └ ai1(sfu/deg) └ ai2(sfu/deg^2)

Fed those three numbers, plus the receiver and satellite positions and the
epoch, the NeQuick-G model (here the compiled ``nequick`` package, JRC/ICTP/ESA
implementation) returns the Slant Total Electron Content (STEC) in TECU.  The
code-phase delay on a single carrier f is

    I_f [m] = (40.3 / f^2) * STEC[el/m^2] = (40.3e16 / f^2) * STEC[TECU]

For the SAS authenticator we only need the E1 slant delay ``I_E1``; the existing
authenticator code turns it into the E1<->E6 differential via the frequency
factor (f1^2/f6^2 - 1) ~ 0.518 (TAES 2023, Eq. 14/17-18/24).

IMPORTANT — argument order of nequick.compute_stec:
    The published README example shows (epoch, lat, lon, ...) but the actual
    compiled binding validates the SECOND coordinate as latitude, i.e. the order
    is (epoch, LON, LAT, alt, sat_LON, sat_LAT, sat_alt).  This was verified
    empirically (a longitude sweep peaks at local solar time ~14 h).  We call it
    in that order here.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

# Galileo carrier frequencies (Hz) — keep in sync with Module_SatelliteAuthenticator
F1_HZ = 1575.42e6  # E1
F6_HZ = 1278.75e6  # E6

# Code-phase ionospheric delay per TECU on E1:  40.3 / f1^2 * 1e16  ~ 0.1624 m/TECU
IONO_M_PER_TECU_E1 = 40.3e16 / (F1_HZ ** 2)

# WGS84 ellipsoid
_WGS84_A = 6378137.0
_WGS84_F = 1.0 / 298.257223563
_WGS84_B = _WGS84_A * (1.0 - _WGS84_F)
_WGS84_E2 = _WGS84_F * (2.0 - _WGS84_F)
_WGS84_EP2 = _WGS84_E2 / (1.0 - _WGS84_E2)

try:
    from nequick import NeQuick  # compiled JRC NeQuick-G binding
    NEQUICK_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    NeQuick = None  # type: ignore
    NEQUICK_AVAILABLE = False


def ecef_to_geodetic(x: float, y: float, z: float) -> Tuple[float, float, float]:
    """Convert ECEF (m) to WGS84 geodetic (lat_deg, lon_deg, alt_m) via Bowring."""
    lon = math.atan2(y, x)
    p = math.hypot(x, y)
    if p < 1e-9:  # at a pole
        lat = math.copysign(math.pi / 2.0, z)
        alt = abs(z) - _WGS84_B
        return math.degrees(lat), math.degrees(lon), alt
    theta = math.atan2(z * _WGS84_A, p * _WGS84_B)
    sin_t, cos_t = math.sin(theta), math.cos(theta)
    lat = math.atan2(z + _WGS84_EP2 * _WGS84_B * sin_t ** 3,
                     p - _WGS84_E2 * _WGS84_A * cos_t ** 3)
    sin_lat = math.sin(lat)
    n = _WGS84_A / math.sqrt(1.0 - _WGS84_E2 * sin_lat ** 2)
    alt = p / math.cos(lat) - n
    return math.degrees(lat), math.degrees(lon), alt


def geodetic_to_ecef(lat_deg: float, lon_deg: float, alt_m: float) -> Tuple[float, float, float]:
    """Convert WGS84 geodetic (deg, deg, m) to ECEF (m)."""
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    sin_lat, cos_lat = math.sin(lat), math.cos(lat)
    n = _WGS84_A / math.sqrt(1.0 - _WGS84_E2 * sin_lat ** 2)
    x = (n + alt_m) * cos_lat * math.cos(lon)
    y = (n + alt_m) * cos_lat * math.sin(lon)
    z = (n * (1.0 - _WGS84_E2) + alt_m) * sin_lat
    return x, y, z


def elevation_deg(rx_lat: float, rx_lon: float, rx_alt: float,
                  sat_x: float, sat_y: float, sat_z: float) -> float:
    """Elevation angle (deg) of a satellite (ECEF) seen from a geodetic receiver."""
    rx = geodetic_to_ecef(rx_lat, rx_lon, rx_alt)
    los = (sat_x - rx[0], sat_y - rx[1], sat_z - rx[2])
    los_norm = math.sqrt(sum(c * c for c in los))
    if los_norm < 1e-9:
        return 90.0
    lat, lon = math.radians(rx_lat), math.radians(rx_lon)
    # Geodetic up (local vertical) unit vector
    up = (math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat))
    s = sum(los[i] * up[i] for i in range(3)) / los_norm
    return math.degrees(math.asin(max(-1.0, min(1.0, s))))


def _as_naive_utc(epoch: datetime) -> datetime:
    """NeQuick's C binding expects a naive UTC datetime."""
    if epoch.tzinfo is not None:
        epoch = epoch.astimezone(timezone.utc).replace(tzinfo=None)
    return epoch


def estimate_iono_delay_e1_m(
    ai0: float,
    ai1: float,
    ai2: float,
    rx_lat: float,
    rx_lon: float,
    rx_alt: float,
    sat_x: float,
    sat_y: float,
    sat_z: float,
    epoch: datetime,
) -> Dict[str, Any]:
    """
    Estimate the E1 slant ionospheric code delay (meters) with NeQuick-G.

    Args:
        ai0, ai1, ai2: Galileo broadcast ionospheric coefficients (RINEX GAL line).
        rx_lat, rx_lon, rx_alt: receiver WGS84 geodetic position (deg, deg, m).
        sat_x, sat_y, sat_z: satellite ECEF position (m).
        epoch: measurement epoch (UTC datetime; tz-aware or naive).

    Returns a dict with:
        available     : bool — whether NeQuick produced a value
        iono_e1_m     : float|None — E1 slant code delay [m]
        stec_tecu     : float|None — slant TEC [TECU]
        vtec_tecu     : float|None — vertical TEC at the receiver [TECU]
        elevation_deg : float — satellite elevation
        sat_lat/lon/alt : satellite geodetic position
        error         : str|None
    """
    sat_lat, sat_lon, sat_alt = ecef_to_geodetic(sat_x, sat_y, sat_z)
    elev = elevation_deg(rx_lat, rx_lon, rx_alt, sat_x, sat_y, sat_z)
    out: Dict[str, Any] = {
        "available": False,
        "iono_e1_m": None,
        "stec_tecu": None,
        "vtec_tecu": None,
        "elevation_deg": elev,
        "sat_lat": sat_lat,
        "sat_lon": sat_lon,
        "sat_alt": sat_alt,
        "error": None,
    }

    if not NEQUICK_AVAILABLE:
        out["error"] = "nequick package not installed (pip install nequick)"
        return out

    try:
        nq = NeQuick(float(ai0), float(ai1), float(ai2))
        ep = _as_naive_utc(epoch)
        # NB: order is (epoch, LON, LAT, alt, sat_LON, sat_LAT, sat_alt) — verified.
        stec = float(nq.compute_stec(ep, rx_lon, rx_lat, rx_alt,
                                     sat_lon, sat_lat, sat_alt))
        try:
            vtec = float(nq.compute_vtec(ep, rx_lon, rx_lat))
        except Exception:
            vtec = None
        out["stec_tecu"] = stec
        out["vtec_tecu"] = vtec
        out["iono_e1_m"] = stec * IONO_M_PER_TECU_E1
        out["available"] = True
    except Exception as exc:  # pragma: no cover - defensive
        out["error"] = f"NeQuick computation failed: {exc}"

    return out
