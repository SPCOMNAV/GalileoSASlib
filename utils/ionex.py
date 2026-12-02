"""
utils/ionex.py
--------------
IONEX TEC-map ionospheric correction (UPC IonSAT global ionospheric maps).

Downloads the UQRG rapid GIM (15-min resolution) from chapman.upc.es, parses
the IONEX 1.0 grid, and estimates the E1 slant ionospheric code delay for a
receiver→satellite line of sight — same return shape as
``utils.ionosphere.estimate_iono_delay_e1_m`` (NeQuick-G) so the authenticator
can treat both sources interchangeably.

Chain position (SatelliteAuthenticator ``iono_correction``):
    iono_free (dual-frequency measured)  >  maps (this module)  >  NeQuick-G

Design notes:
  * The UPC archive publishes day directories ``{doy}_{yymmdd}.15min`` with
    ``uqrg{doy}0.{yy}i.Z`` (Unix compress / LZW). Files for the current day are
    often INCOMPLETE stubs (a few KB with only the DCB header) — the fetcher
    validates completeness (>= MIN_MAPS TEC maps + END OF FILE) and walks back
    up to ``max_days_back`` days until a complete file is found.
  * .Z decompression: ``unlzw3`` (pure python) if installed, else the system
    ``gzip -d`` (GNU gzip decompresses LZW). Both guarded — no hard dependency.
  * Interpolation follows the IONEX recommendation: consecutive maps are
    interpolated at sun-fixed longitude (rotate by the elapsed fraction of a
    day), bilinear in lat/lon.
  * Single-layer mapping at the grid shell height (450 km for UQRG):
    STEC = VTEC(IPP) / cos(z'),  sin z' = R/(R+h)·cos(el).
"""

from __future__ import annotations

import math
import re
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import requests

from utils.site import http_timeout
from utils.ionosphere import (
    IONO_M_PER_TECU_E1,
    elevation_deg as _elevation_deg,
)

# ── Source configuration ─────────────────────────────────────────────────────

UPC_RAPID_BASE = "https://chapman.upc.es/tomion/rapid"

EARTH_RADIUS_KM = 6371.0

# A complete UQRG day file holds 97 maps (96×15 min + 24:00). Anything with
# fewer than this is treated as a stub/partial upload and skipped.
MIN_MAPS = 8

_MISSING_TEC = 9999  # IONEX "no data" sentinel


def _log_default(msg: str) -> None:
    print(f"[ionex] {msg}")


# ── .Z (Unix compress) decompression ─────────────────────────────────────────

def _decompress_z(data: bytes) -> Optional[bytes]:
    """Decompress LZW ``.Z`` bytes via unlzw3, falling back to system gzip."""
    try:
        from unlzw3 import unlzw  # type: ignore
        return bytes(unlzw(data))
    except ImportError:
        pass
    except Exception:
        return None
    gzip_exe = shutil.which("gzip")
    if gzip_exe:
        try:
            proc = subprocess.run([gzip_exe, "-dc"], input=data,
                                  capture_output=True, timeout=60)
            if proc.returncode == 0 and proc.stdout:
                return proc.stdout
        except Exception:
            return None
    return None


# ── Fetch ─────────────────────────────────────────────────────────────────────

def _upc_candidates(day: datetime) -> List[Tuple[str, str]]:
    """(url, local_name) candidates for one UTC day, best product first."""
    doy = day.timetuple().tm_yday
    yy = day.year % 100
    ddir = f"{UPC_RAPID_BASE}/{day.year}/{doy:03d}_{yy:02d}{day.month:02d}{day.day:02d}.15min"
    short = f"uqrg{doy:03d}0.{yy:02d}i"
    longn = f"UPC0OPSRAP_{day.year}{doy:03d}0000_01D_15M_GIM.INX"
    return [
        (f"{ddir}/{short}.Z", short),
        (f"{ddir}/{longn}.Z", f"{longn}"),
    ]


def _looks_complete(text: str) -> bool:
    """Complete = enough TEC maps and every opened map is closed.

    UPC UQRG files end at ``END OF RMS MAP`` without an ``END OF FILE`` label,
    so completeness is judged by paired map markers (also catches mid-map
    truncation), not by the optional trailer.
    """
    n_start = text.count("START OF TEC MAP")
    return n_start >= MIN_MAPS and text.count("END OF TEC MAP") == n_start


def fetch_ionex(epoch_utc: datetime,
                output_dir: Path,
                max_days_back: int = 3,
                logger: Callable[[str], None] = _log_default,
                ) -> Tuple[Optional[Path], Optional[str]]:
    """Download (or reuse a cached) complete IONEX file covering ``epoch_utc``.

    Walks back up to ``max_days_back`` days when the target day is missing or
    still a stub (the UPC rapid product lags ~1-2 days). Returns
    ``(path, None)`` on success or ``(None, error)`` on failure.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if epoch_utc.tzinfo is not None:
        epoch_utc = epoch_utc.astimezone(timezone.utc).replace(tzinfo=None)

    errors: List[str] = []
    for back in range(max_days_back + 1):
        day = epoch_utc - timedelta(days=back)
        for url, name in _upc_candidates(day):
            cached = output_dir / name
            if cached.exists():
                try:
                    if _looks_complete(cached.read_text(errors="ignore")):
                        logger(f"Using cached IONEX: {cached.name}")
                        return cached, None
                except OSError:
                    pass
            try:
                resp = requests.get(url, timeout=http_timeout(read=120))
            except requests.RequestException as exc:
                errors.append(f"{url}: {exc.__class__.__name__}")
                continue
            if resp.status_code != 200 or not resp.content:
                errors.append(f"{url}: HTTP {resp.status_code}")
                continue
            raw = _decompress_z(resp.content)
            if raw is None:
                errors.append(f"{url}: .Z decompression failed "
                              "(pip install unlzw3 or install gzip)")
                continue
            text = raw.decode("ascii", errors="ignore")
            if not _looks_complete(text):
                # Current-day stubs (few KB, DCB header only) land here.
                errors.append(f"{url}: incomplete/stub "
                              f"({text.count('START OF TEC MAP')} maps)")
                continue
            cached.write_text(text)
            logger(f"Downloaded IONEX {name} "
                   f"({len(resp.content)/1024:.0f} KB → {len(text)/1024:.0f} KB, "
                   f"{text.count('START OF TEC MAP')} maps)")
            return cached, None
    return None, "; ".join(errors[-4:]) if errors else "no candidates tried"


# ── Parse ─────────────────────────────────────────────────────────────────────

def parse_ionex(path: Path) -> Dict[str, Any]:
    """Parse an IONEX 1.0 file into a TEC grid.

    Returns dict: epochs (list[datetime], UTC naive), lats (ndarray desc),
    lons (ndarray asc), height_km, maps (ndarray [n_epochs, n_lat, n_lon] in
    TECU, NaN = missing), exponent.
    Raises ValueError on malformed content.
    """
    lines = Path(path).read_text(errors="ignore").splitlines()
    exponent = -1
    hgt = 450.0
    lat1 = lat2 = dlat = lon1 = lon2 = dlon = None

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        label = line[60:].strip()
        if label == "EXPONENT":
            exponent = int(line[:60].split()[0])
        elif label == "HGT1 / HGT2 / DHGT":
            hgt = float(line[:60].split()[0])
        elif label == "LAT1 / LAT2 / DLAT":
            lat1, lat2, dlat = (float(x) for x in line[:60].split()[:3])
        elif label == "LON1 / LON2 / DLON":
            lon1, lon2, dlon = (float(x) for x in line[:60].split()[:3])
        elif label == "END OF HEADER":
            i += 1
            break
        i += 1
    if None in (lat1, lat2, dlat, lon1, lon2, dlon):
        raise ValueError("IONEX header missing LAT/LON grid definition")

    n_lat = int(round((lat2 - lat1) / dlat)) + 1
    n_lon = int(round((lon2 - lon1) / dlon)) + 1
    lats = np.array([lat1 + k * dlat for k in range(n_lat)])
    lons = np.array([lon1 + k * dlon for k in range(n_lon)])

    epochs: List[datetime] = []
    maps: List[np.ndarray] = []
    rms_maps: List[np.ndarray] = []
    cur: Optional[np.ndarray] = None
    cur_kind: Optional[str] = None  # "tec" | "rms"

    while i < n:
        line = lines[i]
        label = line[60:].strip()
        if label == "START OF TEC MAP":
            cur, cur_kind = np.full((n_lat, n_lon), np.nan), "tec"
        elif label == "START OF RMS MAP":
            cur, cur_kind = np.full((n_lat, n_lon), np.nan), "rms"
        elif label == "EPOCH OF CURRENT MAP" and cur_kind == "tec":
            # (RMS maps repeat the epochs — record them once, from TEC maps.)
            y, mo, d, h, mi, s = (int(x) for x in line[:60].split()[:6])
            # IONEX closes the day with a 24:00:00 map — roll into the next day.
            epochs.append(datetime(y, mo, d) + timedelta(hours=h, minutes=mi,
                                                         seconds=s))
        elif label == "LAT/LON1/LON2/DLON/H" and cur is not None:
            lat_v = float(line[2:8])
            row_idx = int(round((lat_v - lat1) / dlat))
            vals: List[int] = []
            i += 1
            while i < n and len(vals) < n_lon:
                data_line = lines[i]
                # Data rows are 16I5 numbers filling up to 80 cols; label lines
                # carry an alphabetic label in cols 61-80 — that ends the row.
                if any(c.isalpha() for c in data_line[60:]):
                    break
                vals.extend(int(data_line[k:k + 5])
                            for k in range(0, len(data_line.rstrip('\n')), 5)
                            if data_line[k:k + 5].strip())
                i += 1
            row = np.array(vals[:n_lon], dtype=float)
            row[row == _MISSING_TEC] = np.nan
            if 0 <= row_idx < n_lat and row.size == n_lon:
                cur[row_idx] = row * (10.0 ** exponent)
            continue  # i already advanced past the data lines
        elif label == "END OF TEC MAP" and cur_kind == "tec":
            maps.append(cur)
            cur, cur_kind = None, None
        elif label == "END OF RMS MAP" and cur_kind == "rms":
            rms_maps.append(cur)
            cur, cur_kind = None, None
        elif label == "END OF FILE":
            break
        i += 1

    if not maps or len(maps) != len(epochs):
        raise ValueError(f"IONEX parse mismatch: {len(maps)} maps, "
                         f"{len(epochs)} epochs")
    return {
        "epochs": epochs,
        "lats": lats,
        "lons": lons,
        "height_km": hgt,
        "maps": np.stack(maps),
        "rms_maps": np.stack(rms_maps) if len(rms_maps) == len(maps) else None,
        "exponent": exponent,
        "source_file": str(path),
    }


# ── Interpolation ────────────────────────────────────────────────────────────

def _bilinear(grid: Dict[str, Any], map_idx: int, lat: float, lon: float,
              kind: str = "maps") -> float:
    """Bilinear VTEC at (lat, lon) from one map. NaN-tolerant via nearest fill."""
    lats, lons = grid["lats"], grid["lons"]
    tec = grid[kind][map_idx]
    # wrap longitude into grid range
    while lon < lons[0]:
        lon += 360.0
    while lon > lons[-1]:
        lon -= 360.0
    lat = min(max(lat, min(lats[0], lats[-1])), max(lats[0], lats[-1]))

    fi = (lat - lats[0]) / (lats[1] - lats[0])
    fj = (lon - lons[0]) / (lons[1] - lons[0])
    i0 = int(np.clip(math.floor(fi), 0, len(lats) - 2))
    j0 = int(np.clip(math.floor(fj), 0, len(lons) - 2))
    di, dj = fi - i0, fj - j0
    block = tec[i0:i0 + 2, j0:j0 + 2]
    if np.isnan(block).any():
        finite = block[np.isfinite(block)]
        if finite.size == 0:
            return float("nan")
        block = np.where(np.isfinite(block), block, finite.mean())
    return float(block[0, 0] * (1 - di) * (1 - dj) + block[1, 0] * di * (1 - dj)
                 + block[0, 1] * (1 - di) * dj + block[1, 1] * di * dj)


def interpolate_vtec(grid: Dict[str, Any], epoch: datetime,
                     lat: float, lon: float,
                     kind: str = "maps") -> Optional[float]:
    """VTEC (TECU) at epoch/lat/lon — sun-fixed rotation between maps.

    ``kind='maps'`` reads the TEC maps, ``kind='rms_maps'`` the RMS maps
    (map formal uncertainty, TECU) when the file provides them.
    """
    if grid.get(kind) is None:
        return None
    if epoch.tzinfo is not None:
        epoch = epoch.astimezone(timezone.utc).replace(tzinfo=None)
    epochs = grid["epochs"]
    # Out-of-span epochs (routine live case: the rapid product lags 1-2 days,
    # so today's query reads yesterday's file): extrapolate from the nearest
    # map at SUN-FIXED longitude — the diurnal TEC pattern follows local solar
    # time, so rotating by the elapsed fraction of a day preserves it. The
    # caller is responsible for inflating σ with the staleness (see
    # estimate_iono_delay_e1_maps / stale_hours).
    if epoch <= epochs[0]:
        rot = 360.0 * (epochs[0] - epoch).total_seconds() / 86400.0
        return _bilinear(grid, 0, lat, lon - rot, kind)
    if epoch >= epochs[-1]:
        rot = 360.0 * (epoch - epochs[-1]).total_seconds() / 86400.0
        return _bilinear(grid, len(epochs) - 1, lat, lon + rot, kind)
    hi = next(k for k, e in enumerate(epochs) if e >= epoch)
    lo = hi - 1
    span = (epochs[hi] - epochs[lo]).total_seconds()
    w = (epoch - epochs[lo]).total_seconds() / span if span > 0 else 0.0
    # IONEX-recommended: consecutive maps interpolated at sun-fixed longitude
    rot_lo = 360.0 * (epoch - epochs[lo]).total_seconds() / 86400.0
    rot_hi = 360.0 * (epochs[hi] - epoch).total_seconds() / 86400.0
    v_lo = _bilinear(grid, lo, lat, lon + rot_lo, kind)
    v_hi = _bilinear(grid, hi, lat, lon - rot_hi, kind)
    if math.isnan(v_lo) or math.isnan(v_hi):
        return None
    return (1.0 - w) * v_lo + w * v_hi


# ── Geometry: azimuth + ionospheric pierce point ─────────────────────────────

def _azimuth_deg(rx_lat: float, rx_lon: float, rx_alt: float,
                 sat_x: float, sat_y: float, sat_z: float) -> float:
    """Azimuth (deg, from North, clockwise) of the satellite seen from rx."""
    from utils.ionosphere import geodetic_to_ecef
    rx = np.array(geodetic_to_ecef(rx_lat, rx_lon, rx_alt))
    los = np.array([sat_x, sat_y, sat_z]) - rx
    los /= np.linalg.norm(los)
    lat_r, lon_r = math.radians(rx_lat), math.radians(rx_lon)
    east = np.array([-math.sin(lon_r), math.cos(lon_r), 0.0])
    north = np.array([-math.sin(lat_r) * math.cos(lon_r),
                      -math.sin(lat_r) * math.sin(lon_r), math.cos(lat_r)])
    return math.degrees(math.atan2(float(los @ east), float(los @ north))) % 360.0


def _pierce_point(rx_lat: float, rx_lon: float, el_deg: float, az_deg: float,
                  shell_km: float) -> Tuple[float, float]:
    """Single-layer ionospheric pierce point (lat, lon in degrees)."""
    el, az = math.radians(el_deg), math.radians(az_deg)
    phi, lam = math.radians(rx_lat), math.radians(rx_lon)
    ratio = EARTH_RADIUS_KM / (EARTH_RADIUS_KM + shell_km)
    psi = math.pi / 2.0 - el - math.asin(ratio * math.cos(el))
    lat_i = math.asin(math.sin(phi) * math.cos(psi)
                      + math.cos(phi) * math.sin(psi) * math.cos(az))
    lon_i = lam + math.asin(math.sin(psi) * math.sin(az) / math.cos(lat_i))
    return math.degrees(lat_i), math.degrees(lon_i)


def _mapping_function(el_deg: float, shell_km: float) -> float:
    """Single-layer obliquity factor VTEC→STEC."""
    ratio = EARTH_RADIUS_KM / (EARTH_RADIUS_KM + shell_km)
    sin_zp = ratio * math.cos(math.radians(el_deg))
    return 1.0 / math.sqrt(max(1.0 - sin_zp * sin_zp, 1e-6))


# ── Main entry — mirrors utils.ionosphere.estimate_iono_delay_e1_m ───────────

def estimate_iono_delay_e1_maps(grid: Dict[str, Any],
                                rx_lat: float, rx_lon: float, rx_alt_m: float,
                                sat_x: float, sat_y: float, sat_z: float,
                                epoch: datetime) -> Dict[str, Any]:
    """E1 slant ionospheric delay from a parsed IONEX grid.

    Same return contract as the NeQuick wrapper: dict with available,
    iono_e1_m, stec_tecu, vtec_tecu, elevation_deg, error (+ ipp_lat/ipp_lon,
    source='maps').
    """
    out: Dict[str, Any] = {
        "available": False, "source": "maps",
        "iono_e1_m": None, "stec_tecu": None, "vtec_tecu": None,
        "sigma_iono_e1_m": None,  # from the file's RMS maps (+staleness)
        "stale_hours": 0.0,       # hours outside the file's map span
        "elevation_deg": None, "ipp_lat": None, "ipp_lon": None,
        "ionex_file": grid.get("source_file"), "error": None,
    }
    try:
        el = _elevation_deg(rx_lat, rx_lon, rx_alt_m, sat_x, sat_y, sat_z)
        out["elevation_deg"] = el
        if el <= 0.0:
            out["error"] = "satellite below horizon"
            return out
        az = _azimuth_deg(rx_lat, rx_lon, rx_alt_m, sat_x, sat_y, sat_z)
        shell = float(grid.get("height_km") or 450.0)
        ipp_lat, ipp_lon = _pierce_point(rx_lat, rx_lon, el, az, shell)
        out["ipp_lat"], out["ipp_lon"] = ipp_lat, ipp_lon
        vtec = interpolate_vtec(grid, epoch, ipp_lat, ipp_lon)
        if vtec is None or math.isnan(vtec):
            out["error"] = "no TEC data at pierce point/epoch"
            return out
        mf = _mapping_function(el, shell)
        stec = vtec * mf
        out["vtec_tecu"] = float(vtec)
        out["stec_tecu"] = float(stec)
        out["iono_e1_m"] = float(stec * IONO_M_PER_TECU_E1)
        # Staleness: hours the requested epoch falls outside the map span
        # (sun-fixed extrapolation is used there — see interpolate_vtec).
        _ep = epoch
        if _ep.tzinfo is not None:
            _ep = _ep.astimezone(timezone.utc).replace(tzinfo=None)
        epochs = grid["epochs"]
        stale_s = max(0.0, (epochs[0] - _ep).total_seconds(),
                      (_ep - epochs[-1]).total_seconds())
        out["stale_hours"] = stale_s / 3600.0
        # Formal map uncertainty at the pierce point → σ of the E1 slant
        # delay, inflated with staleness (~+0.3 m/h; caps at NeQuick-level
        # quality after ~half a day, which is the honest expectation).
        rms = interpolate_vtec(grid, epoch, ipp_lat, ipp_lon, kind="rms_maps")
        base = (float(rms * mf * IONO_M_PER_TECU_E1)
                if rms is not None and not math.isnan(rms) else 1.0)
        out["sigma_iono_e1_m"] = min(base + 0.3 * out["stale_hours"], 3.5)
        out["available"] = True
    except Exception as exc:  # never raise into the auth chain
        out["error"] = f"{exc.__class__.__name__}: {exc}"
    return out


# ── Convenience: fetch + parse with the module's cache-dir convention ────────

def _default_cache_dir() -> Path:
    """executions/{id}/downloads/ionex/ when a pipeline execution is active,
    else results/ionex/ — mirrors Module_EphemeridesManagement."""
    try:
        from utils.execution_context import get_execution_context
        ctx = get_execution_context()
        if ctx.get_execution_id():
            return Path(ctx.get_execution_downloads_dir("ionex"))
    except Exception:
        pass
    try:
        from utils.utils import get_results_subdir
        return Path(get_results_subdir("ionex"))
    except Exception:
        return Path("results") / "ionex"


def ensure_ionex_grid(epoch_utc: datetime,
                      cache_dir: Optional[Path] = None,
                      logger: Callable[[str], None] = _log_default,
                      ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Fetch (with cache + walk-back) and parse the best IONEX for an epoch.

    Returns (grid, None) or (None, error). Never raises.
    """
    try:
        path, err = fetch_ionex(epoch_utc, cache_dir or _default_cache_dir(),
                                logger=logger)
        if path is None:
            return None, err
        return parse_ionex(path), None
    except Exception as exc:
        return None, f"{exc.__class__.__name__}: {exc}"


__all__ = [
    "fetch_ionex",
    "parse_ionex",
    "interpolate_vtec",
    "estimate_iono_delay_e1_maps",
    "ensure_ionex_grid",
]
