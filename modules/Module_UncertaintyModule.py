"""Unified block for Uncertainty Module."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Union

from utils.utils import (
    coerce_bool,
    coerce_float,
    console_log,
    load_schema as _load_schema,
    load_config as _load_config,
    save_config as _save_config,
    now_utc,
)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

MODULE_FILE = "UncertaintyModule"

SPEED_OF_LIGHT_M_PER_S = 299_792_458.0


# ─────────────────────────────────────────────────────────────────────────────
# Schema / Config loaders
# ─────────────────────────────────────────────────────────────────────────────

def load_schema() -> Dict[str, Any]:
    """Load the block schema from JSON."""
    return _load_schema(MODULE_FILE)


def load_config() -> Dict[str, Any]:
    """Load current config values."""
    return _load_config(MODULE_FILE)


def save_config(config: Dict[str, Any]) -> None:
    """Persist config values."""
    _save_config(MODULE_FILE, config)


# ─────────────────────────────────────────────────────────────────────────────
# Helper functions
# ─────────────────────────────────────────────────────────────────────────────

def _meters_to_milliseconds(value: float) -> float:
    """Convert meters to milliseconds using speed of light."""
    return float(value) / SPEED_OF_LIGHT_M_PER_S * 1_000.0


def _debug(msg: str) -> None:
    console_log("UncertaintyModule", msg)


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline
# ─────────────────────────────────────────────────────────────────────────────

# ── Orbit propagation-delay bounds [ms] ──────────────────────────────────────
# Signal propagation time from satellite to ground:
#  * nominal Galileo MEO: 77 ms (zenith) … 97 ms (horizon)   [TAES/NAVITEC]
#  * eccentric-orbit E14/E18 (the SAS satellites, e≈0.162): 57 … 106 ms
#    (perigee at zenith … apogee at low elevation)           [NAVICON26]
# The mask trims the far end: higher mask → shorter worst-case slant.

EARTH_RADIUS_KM = 6371.0
_C_KM_PER_MS = 299.792458

# (semi-major axis [km], eccentricity) per orbit class
_ORBITS = {
    "nominal":   (29600.0, 0.0),
    "eccentric": (27978.0, 0.162),   # E14 / E18
}

# PRNs on the eccentric plane (the only SAS transmitters today)
ECCENTRIC_PRNS = frozenset({14, 18})


def _slant_range_km(radius_km: float, elevation_deg: float) -> float:
    """Slant range receiver→satellite at a given elevation (spherical Earth)."""
    import math
    el = math.radians(elevation_deg)
    re = EARTH_RADIUS_KM
    return math.sqrt(radius_km ** 2 - (re * math.cos(el)) ** 2) - re * math.sin(el)


def propagation_bounds_ms(orbit: str, mask_deg: float) -> Dict[str, float]:
    """[τ_min, τ_max] of the propagation delay for an orbit class + mask."""
    a_km, ecc = _ORBITS.get(orbit, _ORBITS["nominal"])
    r_per, r_apo = a_km * (1.0 - ecc), a_km * (1.0 + ecc)
    # Closest: perigee at zenith. Farthest: apogee at the mask elevation.
    tau_min = _slant_range_km(r_per, 90.0) / _C_KM_PER_MS
    tau_max = _slant_range_km(r_apo, max(mask_deg, 0.0)) / _C_KM_PER_MS
    return {"tau_min_ms": tau_min, "tau_max_ms": tau_max}


def _run_pipeline_legacy(config: Optional[Mapping[str, Any]] = None, **kwargs) -> Dict[str, Any]:
    """Uncertainty budget for snapshot acquisition & the ECS search window.

    Modes (auto-selected by available information):
      * geometry — propagation bounded by orbit class + elevation mask
        (eccentric E14/E18 bounds when any encrypted PRN is eccentric);
        receiver clock from the measured NTP sync when available.
      * manual   — the three legacy hand-entered components (compat).

    The budget is a SECURITY parameter: it bounds where the ECS may honestly
    appear, which is what turns "ECS detected" into "range authenticated ±ε"
    downstream.
    """
    cfg = load_config() or {}
    if config:
        cfg.update(config)
    data = dict(cfg)
    inputs = kwargs.get("inputs") or {}
    g = kwargs.get("globals") or {}

    enabled = coerce_bool(data.get("enabled"), False)
    mode = str(data.get("uncertainty_mode", "geometry")).lower()

    # Legacy fields (meters) support
    legacy_clock_m = data.get("sigma_clock_m")
    legacy_range_m = data.get("sigma_range_m")
    satellite_ms = data.get("satellite_clock_uncertainty_ms")
    propagation_ms = data.get("propagation_uncertainty_ms")
    if satellite_ms is None and legacy_clock_m is not None:
        satellite_ms = _meters_to_milliseconds(coerce_float(legacy_clock_m, 0.0))
    if propagation_ms is None and legacy_range_m is not None:
        propagation_ms = _meters_to_milliseconds(coerce_float(legacy_range_m, 0.0))

    satellite_clock_ms = coerce_float(satellite_ms, 0.05)
    receiver_clock_ms = coerce_float(data.get("receiver_clock_uncertainty_ms"), 0.10)
    propagation_ms_val = coerce_float(propagation_ms, 0.25)

    receiver_clock_source = "config"
    propagation_source = "config"
    orbit = None
    bounds = None
    api_pad_ms = 0.0

    if mode == "geometry":
        # ── Receiver clock: prefer the MEASURED NTP sync accuracy ────────────
        ntp_unc = inputs.get("time_reference_uncertainty_ms")
        if ntp_unc is not None:
            try:
                receiver_clock_ms = max(float(ntp_unc), 0.001)
                receiver_clock_source = "ntp_measured"
            except (TypeError, ValueError):
                pass

        # ── Propagation: orbit-class bound trimmed by the elevation mask ────
        mask_deg = coerce_float(g.get("elevation_mask_deg"), 5.0)
        svids_enc = str(g.get("svid_encrypted", "") or "")
        enc_prns = {int(x) for x in svids_enc.replace(";", ",").split(",")
                    if x.strip().isdigit()}
        orbit = ("eccentric" if (enc_prns & ECCENTRIC_PRNS or not enc_prns)
                 else "nominal")
        bounds = propagation_bounds_ms(orbit, mask_deg)
        # The correlator's prediction is time-only (no τ_prop yet), so the
        # window must cover the FULL possible propagation delay: use the
        # half-span + midpoint as the honest ± budget around the midpoint,
        # and report the midpoint so the correlator can center on it.
        propagation_ms_val = (bounds["tau_max_ms"] - bounds["tau_min_ms"]) / 2.0
        propagation_source = f"orbit_{orbit}_mask_{mask_deg:.0f}deg"

        # ── Satellite clock: ±4 ms bound unless BGD applied (NAVICON26) ─────
        # Galileo broadcast clock offsets can reach ±4 ms; applying the BGDs
        # removes the term. Without them, enforce the bound (a configured
        # value larger than 4 ms is respected as more conservative).
        if coerce_bool(data.get("bgd_applied", False), False):
            satellite_clock_ms = 0.0
        else:
            satellite_clock_ms = max(satellite_clock_ms, 4.0)

        # ── API recording pad (station-commanded snapshots) ─────────────────
        if not coerce_bool(g.get("rf_input_from_file"), True):
            api_pad_ms = coerce_float(data.get("api_recording_pad_ms"), 10.0)

    total = 0.0
    if enabled:
        total = (satellite_clock_ms + receiver_clock_ms
                 + propagation_ms_val + api_pad_ms)

    components = {
        "satellite_clock_ms": satellite_clock_ms,
        "receiver_clock_ms": receiver_clock_ms,
        "receiver_clock_source": receiver_clock_source,
        "propagation_ms": propagation_ms_val,
        "propagation_source": propagation_source,
        "api_recording_pad_ms": api_pad_ms,
    }

    result: Dict[str, Any] = {
        "enabled": enabled,
        "uncertainty_mode": mode,
        "total_uncertainty_ms": total,
        "components": components,
        "executed_at": now_utc().isoformat() + "Z",
    }

    if bounds is not None:
        recs_length_ms = coerce_float(g.get("recs_length"), 16.0)
        result.update({
            "orbit_class": orbit,
            "tau_min_ms": bounds["tau_min_ms"],
            "tau_max_ms": bounds["tau_max_ms"],
            # Midpoint the correlator should add to its time-only prediction
            # once per-PRN τ_prop is wired (Fase 6); until then it documents
            # the systematic offset of the current prediction.
            "tau_mid_ms": (bounds["tau_min_ms"] + bounds["tau_max_ms"]) / 2.0,
            # Recording must cover: ECS length + propagation spread + clocks
            "recommended_recording_ms": (
                recs_length_ms
                + (bounds["tau_max_ms"] - bounds["tau_min_ms"])
                + 2.0 * (satellite_clock_ms + receiver_clock_ms)
                + api_pad_ms),
        })
        _debug(f"Geometry budget [{orbit}, mask {coerce_float(g.get('elevation_mask_deg'), 5.0):.0f}°]: "
               f"τ∈[{bounds['tau_min_ms']:.1f}, {bounds['tau_max_ms']:.1f}] ms, "
               f"rx_clock={receiver_clock_ms:.2f} ms ({receiver_clock_source}), "
               f"total=±{total:.1f} ms, "
               f"rec.recomendada={result['recommended_recording_ms']:.0f} ms")
    else:
        _debug(f"Pipeline params: enabled={enabled} (manual mode)")

    return result


def run_pipeline(
    config: Optional[Mapping[str, Any]] = None,
    inputs: Optional[Mapping[str, Any]] = None,
    globals: Optional[Mapping[str, Any]] = None,
    logger=print,
) -> Dict[str, Any]:
    """Schema-driven entry point.
    consumes: time_reference_uncertainty_ms (optional, from TimeSync)
    produces: total_uncertainty_ms, recommended_recording_ms, tau_mid_ms
    Globals used: elevation_mask_deg, svid_encrypted, rf_input_from_file,
    recs_length (all from ConfigInit)."""
    raw = _run_pipeline_legacy(config=config, inputs=dict(inputs or {}),
                               globals=dict(globals or {}))
    return {
        "outputs": {
            "total_uncertainty_ms": raw.get("total_uncertainty_ms", 0.0),
            "recommended_recording_ms": raw.get("recommended_recording_ms"),
            "tau_mid_ms": raw.get("tau_mid_ms"),
        },
        "summary": {
            "enabled": raw.get("enabled"),
            "uncertainty_mode": raw.get("uncertainty_mode"),
            "total_uncertainty_ms": raw.get("total_uncertainty_ms"),
            "recommended_recording_ms": raw.get("recommended_recording_ms"),
        },
        "data": raw,
    }


run_pipeline.__contract_version__ = "1.0"


def run_pipeline_from_json(payload: Union[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """Execute the uncertainty pipeline from a JSON-compatible payload."""
    import json

    if isinstance(payload, str):
        try:
            config_map = json.loads(payload.strip() or "{}")
        except json.JSONDecodeError as exc:
            raise ValueError("Invalid JSON payload for uncertainty pipeline") from exc
    elif isinstance(payload, Mapping):
        config_map = payload
    else:
        raise TypeError("Uncertainty payload must be a mapping or JSON string")

    return run_pipeline(config_map)


# ─────────────────────────────────────────────────────────────────────────────
# Exports
# ─────────────────────────────────────────────────────────────────────────────

__all__ = [
    "load_schema",
    "load_config",
    "save_config",
    "run_pipeline",
    "run_pipeline_from_json",
    "SPEED_OF_LIGHT_M_PER_S",
]
