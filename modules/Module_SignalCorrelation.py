"""
Module_SignalCorrelation - Galileo E1/E6 Signal Correlation Pipeline

This module provides signal correlation for Galileo E1B, E1C, E6B, and E6C signals.
It uses modular subcomponents from the modules.correlation package.

Main entry point: run_pipeline()
"""
from __future__ import annotations

import json
import math
import time as _time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    np = None
    HAS_NUMPY = False

from utils.utils import (
    load_json_file,
    save_json_file,
    console_log,
    BASE_DIR,
    SCHEMA_DIR,
    CONFIG_DIR,
    get_results_subdir,
)

# Import from correlation submodules
from .correlation import (
    # Constants
    E6_CHIP_RATE_HZ, E6_CODE_LENGTH_CHIPS, E6_CARRIER_HZ,
    E1_CHIP_RATE_HZ, E1_CODE_LENGTH_CHIPS, E1_CARRIER_HZ,
    # Loading
    load_samples_sc16_window,
    load_chips_for_band,
    load_e6b_chips, load_e6c_chips, load_e1b_chips,
    load_ecs_from_hex, load_ecs_from_results,
    # Signal processing
    compute_correlation,
    correlate_full_signal,
    search_doppler_range, search_doppler_fine,
    perform_acquisition, AcquisitionResult,
    # Metrics
    calculate_ppsp_db, interpolate_caf_peak_1d,
    estimate_cn0_gonzalo_salcedo,
    # Peak detection
    find_first_peak,
    # Visualization
    save_correlation_plot,
)


############################################################ Schema / Config loaders #################################

def load_schema() -> Dict[str, Any]:
    """Load the block schema from JSON."""
    return load_json_file(SCHEMA_DIR / "SignalCorrelation_schema.json")


def load_config() -> Dict[str, Any]:
    """Load current config values."""
    return load_json_file(CONFIG_DIR / "SignalCorrelation.json")


def save_config(config: Dict[str, Any]) -> None:
    """Persist config values."""
    save_json_file(CONFIG_DIR / "SignalCorrelation.json", config)


############################################################# Helper functions ########################################

def _debug(msg: str) -> None:
    console_log("SignalCorrelation", msg)


def _check_numpy() -> None:
    """Verify numpy is available."""
    if not HAS_NUMPY:
        raise RuntimeError("numpy is required for signal correlation but is not installed")


_save_correlation_plot = save_correlation_plot


class ParameterConflictError(RuntimeError):
    """Raised when the same datum arrives from two sources (config / consumes /
    globals) with different concrete values. The block stops instead of
    silently choosing one (see ``_resolve``)."""


def _is_set(value: Any) -> bool:
    """A value counts as provided unless it is None, an empty string or the
    'auto' sentinel. Unset values fall through to the next source / default."""
    if value is None:
        return False
    if isinstance(value, str) and value.strip().lower() in ("", "auto"):
        return False
    return True


def _resolve(label: str, default: Any, *candidates) -> Any:
    """Resolve one datum from several ``(source_name, value)`` candidates.

    Single source of truth: inter-block data comes from the schema ``consumes``
    (``inputs``) and the ``globals`` broadcast. If two sources give *concrete*
    but *different* values the run stops with :class:`ParameterConflictError`
    instead of silently picking one. Returns the agreed value, or ``default``.
    """
    found = [(name, v) for name, v in candidates if _is_set(v)]
    if len({v for _, v in found}) > 1:
        detail = ", ".join(f"{name}={v!r}" for name, v in found)
        raise ParameterConflictError(
            f"SignalCorrelation: '{label}' is defined in more than one place with "
            f"different values ({detail}). Define it in a single place.")
    return found[0][1] if found else default


def _first(*candidates) -> Any:
    """Return the first 'set' value (precedence, no conflict check). Used where
    a live value legitimately overrides a configured default (snapshot paths)."""
    for v in candidates:
        if _is_set(v):
            return v
    return ""


def _select_ecs_candidate(iq_full, candidates, doppler_seed_hz, fs_hz, prn, debug=lambda *_: None):
    """Pick the snapshot-epoch ECS candidate that actually correlates.

    The SDR starts recording ~+2-3 s after the nominal timestamp, so only the ECS
    for the *true* second is present in the snapshot. RECSDecryption decrypts a few
    candidates (snapshot_epoch + each offset); here we correlate each over the full
    window (n_pdi=1, coherent — the ECS is a single aperiodic 16 ms code) at a small
    Doppler grid around the E6B seed, and keep the one with the strongest PPSP.
    Candidates are tried in order (most-probable offset first) and we stop early on
    a clear peak.  Returns (ecs_chips, gst_recs_start_s, offset_sec, ppsp_db,
    best_doppler_hz) or (None, None, None, None, doppler_seed_hz) if nothing usable.

    Wrong candidates sit at PPSP < ~1 dB while the right one is > 10 dB, so the
    selection is unambiguous even with a coarse Doppler seed.

    Doppler bins are correlated ONE AT A TIME over the full window. Passing the
    whole grid to perform_acquisition would allocate a (20 Ms × N) CAF — several
    GiB → MemoryError. The precise Doppler we find here is returned so the main
    E6C block can reuse it with a single bin (no big array, no fine search needed).
    """
    bins = np.arange(doppler_seed_hz - 60.0, doppler_seed_hz + 60.5, 20.0)
    best = (None, None, None, -99.0, float(doppler_seed_hz))  # chips,gst,off,ppsp,dopp
    for cand in candidates:
        try:
            chips = load_ecs_from_hex(cand.get("ecs_hex"))
        except Exception:
            continue
        c_ppsp, c_dopp = -99.0, float(doppler_seed_hz)
        for fd in bins:
            try:
                acq = perform_acquisition(
                    signal_rx=iq_full, replica_chips=chips, fs_hz=fs_hz,
                    doppler_bins=np.array([float(fd)]), chip_rate_hz=E6_CHIP_RATE_HZ,
                    carrier_freq_hz=E6_CARRIER_HZ, nc_coherent=1, n_pdi=1,
                    correct_code_doppler=True, use_boc=False,
                    cp_est_ini=0, ns_acq=int(iq_full.size),  # scan the WHOLE snapshot
                )
            except Exception as e:
                debug(f"  E6C PRN {prn}: cand off {cand.get('offset_sec')}s fd {fd:.0f} acq err: {e!r}")
                continue
            prof = (np.abs(acq.caf_pdi) if np.iscomplexobj(acq.caf_pdi) else acq.caf_pdi)[:, 0].astype(np.float64)
            pidx = int(np.argmax(prof)); peak = float(prof[pidx])
            mask = np.ones(prof.size, bool)
            mask[max(0, pidx - 300):pidx + 301] = False
            sec = float(np.max(prof[mask])) if mask.any() else 1e-12
            ppsp = 10.0 * math.log10(peak / (sec + 1e-12)) if peak > 0 else -99.0
            if ppsp > c_ppsp:
                c_ppsp, c_dopp = ppsp, float(fd)
            del acq, prof
        debug(f"  E6C PRN {prn}: candidate offset {cand.get('offset_sec'):+d}s "
              f"(epoch {cand.get('gst_recs_start_s')}) → PPSP {c_ppsp:.2f} dB @ {c_dopp:.0f} Hz")
        if c_ppsp > best[3]:
            best = (chips, cand.get("gst_recs_start_s"), cand.get("offset_sec"), c_ppsp, c_dopp)
        if c_ppsp >= 8.0:
            break
    if best[0] is not None:
        debug(f"  E6C PRN {prn}: selected ECS offset {best[2]:+d}s "
              f"(epoch {best[1]}, PPSP {best[3]:.2f} dB, Doppler {best[4]:.0f} Hz)")
        return best
    return (None, None, None, None, float(doppler_seed_hz))


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def _run_pipeline_legacy(
    config: Optional[Mapping[str, Any]] = None,
    inputs: Optional[Mapping[str, Any]] = None,
    globals: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Run the signal correlation pipeline.
    
    Automatically detects multi-band mode if iq_path_e1 or prn_list is present.
    
    Args:
        config: Static parameters (own JSON config, optionally overridden).
        inputs: Schema `consumes` payload (ecs_hex/ecs_path, snapshot_path_e1/e6,
            sample_rate_hz, snapshot_gst_sec, gst_recs_start_s,
            total_uncertainty_ms, almanac_visible_satellites).
        globals: ConfigInit broadcast (svid_to_search, svid_encrypted,
            auxiliary_mode, rf_input_path_e1/e6, gst_start_time_sec).
    
    Returns:
        Dictionary with correlation results per PRN
    """
    _check_numpy()
    
    inputs = dict(inputs or {})
    g = dict(globals or {})

    # Static parameters: own JSON config, optionally overridden by `config`.
    base_config = load_config()
    if config:
        base_config.update(config)
    data = base_config

    sample_rate_hz = _resolve(
        "sample_rate_hz", None,
        ("input", inputs.get("sample_rate_hz")),
        ("config", data.get("sample_rate_hz")),
    )
    ecs_hex = inputs.get("ecs_hex")
    ecs_path = inputs.get("ecs_path")
    gst_recs_start_s = inputs.get("gst_recs_start_s")
    # ECS candidates for the snapshot-epoch offset (SDR records ~+2-3 s late).
    # Each is {offset_sec, ecs_hex, gst_recs_start_s, ecs_path}; we keep whichever
    # actually correlates (see _select_ecs_candidate). Empty/single → legacy path.
    ecs_candidates = inputs.get("ecs_candidates") or []
    total_uncertainty_ms = inputs.get("total_uncertainty_ms")
    # Midpoint of the propagation-delay bound (UncertaintyModule geometry
    # mode): centers the ACAS window on where the ECS can physically appear.
    tau_mid_ms = inputs.get("tau_mid_ms")
    predicted_tau_ms = inputs.get("predicted_tau_ms") or {}   # per-PRN, from ephemerides
    # Per-PRN range rate (m/s) predicted from the broadcast ephemeris
    # (EphemeridesManagement). Used to centre a narrow Doppler search window.
    predicted_range_rate_mps = inputs.get("predicted_range_rate_mps") or {}
    # GST start prefers the ConfigInit override (true GST) over the
    # filename-derived value (unreliable if the recorder clock was unsynced).
    _gst0 = float(g.get("gst_start_time_sec") or 0)
    snapshot_gst_sec = _gst0 if _gst0 > 0 else inputs.get("snapshot_gst_sec")
    # Manual GST overrides are typically SWEEP-CALIBRATED (tuned until the
    # correlation aligns), so they already absorb the propagation delay —
    # adding τ_mid on top would shift the ACAS window off the peak. Only the
    # live path (GST from the snapshot timestamp) gets the τ_mid centering.
    gst_is_calibrated_override = _gst0 > 0
    # Snapshot paths: live (consumes) > ConfigInit (globals) > config alias.
    snapshot_path_e6 = _first(
        inputs.get("snapshot_path_e6"),
        g.get("rf_input_path_e6"),
        data.get("iq_file_path"),
    )
    snapshot_path_e1 = _first(
        inputs.get("snapshot_path_e1"),
        g.get("rf_input_path_e1"),
        data.get("iq_path_e1"),
    )
    # PRN lists: ConfigInit globals vs block config (conflict => error); the PRN
    # search list then resolves "auto"/empty against the almanac.
    prn_source = _resolve(
        "svid_to_search", "",
        ("globals svid_to_search", g.get("svid_to_search")),
        ("config prn_list", data.get("prn_list")),
    )
    prn_list = _resolve_prn_list(prn_source, inputs.get("almanac_visible_satellites") or [])
    prn_encrypted_list = _resolve(
        "svid_encrypted", "",
        ("globals svid_encrypted", g.get("svid_encrypted")),
        ("config prn_encrypted_list", data.get("prn_encrypted_list")),
    )
    
    # Determine mode: E6 only, or E1+E6 if auxiliary_mode is E1B/E1C AND E1 snapshot is provided
    aux_mode = _resolve(
        "auxiliary_mode", "off",
        ("globals", g.get("auxiliary_mode")),
        ("config", data.get("auxiliary_mode")),
    )
    e1_enabled = aux_mode in ("E1B", "E1C")
    has_e1 = e1_enabled and bool(snapshot_path_e1)
    
    if has_e1:
        _debug(f"Using multi-band mode (E1+E6), auxiliary_mode={aux_mode}")
    else:
        _debug(f"Using single-band mode (E6 only), auxiliary_mode={aux_mode}")
    
    # Get IQ file path
    iq_file_path_raw = snapshot_path_e6 or data.get("iq_file_path", "")
    if not iq_file_path_raw:
        return {
            "success": False,
            "error": "No IQ file path specified",
            "results": [],
        }
    
    iq_file_path = Path(iq_file_path_raw)
    if not iq_file_path.is_absolute():
        iq_file_path = (BASE_DIR / iq_file_path).resolve()
    
    if not iq_file_path.exists():
        return {
            "success": False,
            "error": f"IQ file not found: {iq_file_path}",
            "results": [],
        }
    
    # Parse parameters - use passed sample_rate_hz if provided, otherwise from config
    fs_hz = float(sample_rate_hz) if sample_rate_hz else float(data.get("sample_rate_hz", 20e6))
    _debug(f"Using sample rate: {fs_hz/1e6:.2f} MHz")
    
    start_sample = int(data.get("start_sample", 0))
    # Publication figure of the full-window ECS correlation (one per encrypted PRN)
    ecs_figure = str(data.get("ecs_correlation_figure", False)).strip().lower() in ("1", "true", "yes")
    num_samples = int(data.get("num_samples", -1))
    
    # Use prn_list from parameter (from ConfigInit / auto-visible) if provided,
    # otherwise from own JSON config.
    # "auto" or empty string means the pipeline already resolved it to the
    # almanac-visible PRN list; if it somehow arrives here unresolved, fall
    # back to config or a sensible default.
    prn_list_raw = prn_list if prn_list else data.get("prn_list", "auto")
    if isinstance(prn_list_raw, str):
        cleaned = prn_list_raw.strip()
        if cleaned.lower() == "auto" or cleaned == "":
            # Unresolved auto — should not happen if pipeline ran Almanac
            _debug("prn_list='auto' reached SignalCorrelation unresolved; using all Galileo PRNs")
            prns = list(range(1, 37))
        else:
            prns = [int(p.strip()) for p in cleaned.split(",") if p.strip().isdigit()]
    elif isinstance(prn_list_raw, list):
        prns = [int(p) for p in prn_list_raw]
    else:
        # No usable PRN list at all — search the whole constellation rather
        # than assuming any particular satellite.
        _debug(f"prn_list has unexpected type {type(prn_list_raw).__name__}; "
               f"using all Galileo PRNs")
        prns = list(range(1, 37))
    _debug(f"PRN list ({len(prns)} sats): {prns}")
    
    # Parse PRNs with ECS (only these will have E6C correlation)
    prn_enc_raw = prn_encrypted_list if prn_encrypted_list else data.get("prn_encrypted_list", "")
    if isinstance(prn_enc_raw, str) and prn_enc_raw.strip():
        prns_with_ecs = [int(p.strip()) for p in prn_enc_raw.split(",") if p.strip().isdigit()]
    elif isinstance(prn_enc_raw, list):
        prns_with_ecs = [int(p) for p in prn_enc_raw]
    else:
        prns_with_ecs = []
    _debug(f"PRNs with ECS (E6C enabled): {prns_with_ecs}")

    # Eccentric L3 satellites (E14/E18) are MISSING from the GSC almanac, so the
    # almanac-driven "auto" search list never includes them even when they are in
    # view. If an encrypted PRN IS in the broadcast ephemeris (present in
    # predicted_range_rate_mps → its orbit is known, e.g. augmented from IGS),
    # add it to the search list so it gets correlated/authenticated.
    # Encrypted PRNs are added regardless of the almanac (the eccentric ones
    # are missing from it); when the ephemerides block ran first it publishes
    # their predicted elevation, so the ones below the elevation mask are
    # skipped instead of correlating every ECS candidate for nothing.
    _pred_el = inputs.get("predicted_elevation_deg") or {}
    _el_mask = float(g.get("elevation_mask_deg", 0.0) or 0.0)
    for _ep in prns_with_ecs:
        _el = _pred_el.get(_ep, _pred_el.get(str(_ep)))
        if _el is not None and _el < _el_mask:
            _debug(f"PRN {_ep}: encrypted but predicted elevation {_el:.1f}° < mask "
                   f"{_el_mask:.0f}° → not searched this pass")
            if _ep in prns:
                prns.remove(_ep)
            continue
        if _ep not in prns:
            prns.append(_ep)
            _debug(f"PRN {_ep}: encrypted → added to search list"
                   + (f" (predicted elevation {_el:.1f}°)" if _el is not None
                      else " (no elevation available: almanac lacks it and ephemerides not yet run)"))
    prns_with_ecs = [p for p in prns_with_ecs if p in prns]

    # Validate that every encrypted PRN is also in the search list. The main
    # loop below iterates over `prns` only, so an encrypted PRN missing from it
    # would never be correlated and the satellite would be silently skipped
    # (no E6C, no authentication). Surface it with a warning instead of dropping
    # it quietly. (Switch this to `raise RuntimeError(...)` for strict mode.)
    _ecs_not_searched = [p for p in prns_with_ecs if p not in prns]
    if _ecs_not_searched:
        _debug(
            f"WARNING: encrypted PRN(s) {_ecs_not_searched} are NOT in the "
            f"search list {prns}; their E6C/ECS will NOT be correlated and "
            f"they will not be authenticated. Add them to svid_to_search."
        )
    
    # Integration parameters (separate for E6 and auxiliary bands)
    # Ni = non-coherent blocks, Nc = coherent periods per block
    # Total integration time: Tint = Nc × Ni × Tcode
    ni_periods_e6 = int(data.get("ni_periods_e6", data.get("ni_periods", 20)))  # Fallback to old param
    ni_periods_aux = int(data.get("ni_periods_aux", max(1, ni_periods_e6 // 4)))  # Default: E6/4 for similar Tint
    nc_coherent_e6 = int(data.get("nc_coherent_e6", 1))   # Nc for E6 (1ms code period)
    nc_coherent_aux = int(data.get("nc_coherent_aux", 1))  # Nc for E1 (4ms code period)
    _debug(f"Using Nc_E6={nc_coherent_e6}, Ni_E6={ni_periods_e6} (Tint={nc_coherent_e6*ni_periods_e6}ms), "
           f"Nc_Aux={nc_coherent_aux}, Ni_Aux={ni_periods_aux} (Tint={nc_coherent_aux*ni_periods_aux*4}ms)")

    doppler_min = float(data.get("doppler_min_hz", -6500.0))
    doppler_max = float(data.get("doppler_max_hz", 6500.0))
    doppler_step = float(data.get("doppler_step_hz", 100.0))

    # Fine Doppler search parameters
    fine_doppler_search = bool(data.get("fine_doppler_search", True))
    fine_doppler_range_hz = float(data.get("fine_doppler_range_hz", 100.0))

    # Ephemeris Doppler assist: when enabled and a predicted range rate is
    # available for the PRN, the coarse Doppler search is centred on the
    # ephemeris-predicted Doppler (per band) ± a narrow window instead of the
    # full ±doppler_max grid. Big CPU saving; default OFF (no behaviour change).
    use_ephemeris_doppler = bool(data.get("use_ephemeris_doppler", False))
    ephemeris_doppler_window_hz = float(data.get("ephemeris_doppler_window_hz", 300.0))

    correct_code_doppler = bool(data.get("correct_code_doppler", True))
    # Propagate the E1B code phase to the E6C/ECS epoch using the range rate
    # (code Doppler). E1B/E6B are measured near the snapshot start while the ECS
    # may sit hundreds of ms later; over that gap the code phase drifts by the
    # satellite range rate (~22 samples for 0.77 s on dataset150626). Without this
    # the E1-E6 residual is dominated by that drift, not by the true bias.
    correct_range_rate = bool(data.get("correct_range_rate", True))
    carrier_hz = float(data.get("carrier_frequency_hz", E6_CARRIER_HZ))
    interpolation_mode = str(data.get("interpolation_mode", "quadratic-polynomial-3-points"))
    ppsp_exclusion_chips = int(data.get("ppsp_exclusion_chips", 50))

    # CAF / PDI parameters (Terris v0.2)
    pdi_method = str(data.get("pdi_method", "NPDI"))
    exp_n_coh = float(data.get("exp_n_coh", 2.0))
    save_all_cafs = bool(data.get("save_all_cafs", False))
    _debug(f"CAF params: pdi_method={pdi_method}, exp_n_coh={exp_n_coh}, save_all_cafs={save_all_cafs}")

    # Build coarse Doppler search grid
    doppler_bins_coarse = np.arange(doppler_min, doppler_max + doppler_step / 2, doppler_step)

    _C_MPS = 299_792_458.0

    def _coarse_doppler_grid(prn, carrier_freq_hz):
        """Coarse Doppler grid for a (PRN, band). With ephemeris assist enabled
        and a predicted range rate available, return a narrow grid centred on the
        predicted Doppler (f_d = -f·ṙ/c); otherwise the full coarse grid."""
        if not use_ephemeris_doppler:
            return doppler_bins_coarse
        rr = None
        if isinstance(predicted_range_rate_mps, dict):
            rr = predicted_range_rate_mps.get(prn, predicted_range_rate_mps.get(str(prn)))
        if rr is None:
            return doppler_bins_coarse
        fd = -float(carrier_freq_hz) * float(rr) / _C_MPS
        grid = np.arange(fd - ephemeris_doppler_window_hz,
                         fd + ephemeris_doppler_window_hz + doppler_step / 2,
                         doppler_step)
        return grid if grid.size else doppler_bins_coarse


    # Load IQ samples
    _debug(f"Loading IQ samples from: {iq_file_path}")
    try:
        iq_full = load_samples_sc16_window(str(iq_file_path), start_sample, num_samples)
    except Exception as e:
        return {
            "success": False,
            "error": f"Failed to load IQ samples: {e}",
            "results": [],
        }
    
    if iq_full.size == 0:
        return {
            "success": False,
            "error": "No IQ samples loaded",
            "results": [],
        }
    
    _debug(f"Loaded {iq_full.size} samples")
    
    # Load E1 IQ samples if available
    iq_full_e1 = None
    fs_hz_e1 = fs_hz  # Assume same sample rate, can be made configurable
    if has_e1:
        e1_path_raw = snapshot_path_e1 or data.get("iq_path_e1", "")
        if e1_path_raw:
            e1_path = Path(e1_path_raw)
            if not e1_path.is_absolute():
                e1_path = (BASE_DIR / e1_path).resolve()
            
            if e1_path.exists():
                try:
                    iq_full_e1 = load_samples_sc16_window(str(e1_path), start_sample, num_samples)
                    _debug(f"Loaded E1 IQ: {iq_full_e1.size} samples from {e1_path}")
                except Exception as e:
                    _debug(f"Failed to load E1 IQ samples: {e}")
            else:
                _debug(f"E1 IQ file not found: {e1_path}")
    
    # Try to load ECS for E6C correlation
    # Priority: 1) ecs_hex parameter (from pipeline), 2) file from results
    ecs_chips = None
    ecs_file = None
    
    if ecs_hex:
        # Use ECS passed from pipeline (from RECSDecryption block)
        try:
            ecs_chips = load_ecs_from_hex(ecs_hex)
            ecs_file = ecs_path or "from_pipeline"
            _debug(f"Loaded ECS from pipeline parameter: {len(ecs_hex)//2} bytes")
        except Exception as e:
            _debug(f"Failed to load ECS from pipeline parameter: {e}")
    
    if ecs_chips is None:
        # Fallback: try to load from results folder
        ecs_data = load_ecs_from_results()
        if ecs_data:
            ecs_hex_file, ecs_file = ecs_data
            try:
                ecs_chips = load_ecs_from_hex(ecs_hex_file)
                _debug(f"Loaded ECS from file: {ecs_file}")
            except Exception as e:
                _debug(f"Failed to load ECS from file: {e}")
    
    if ecs_chips is None:
        _debug("No ECS available - E6C will use public code for all PRNs")

    # ── Interim guard: single-ECS limitation ──────────────────────────────
    # This block transports a SINGLE ECS (`ecs_hex`/`ecs_chips`), but
    # `svid_encrypted` may list several PRNs (prns_with_ecs). The ECS is
    # satellite-specific, so applying one ECS to multiple SVIDs would correlate
    # the wrong code on the other satellites and (without a PPSP gate) report a
    # noise peak as a valid result. Until per-SVID ECS transport exists, restrict
    # the ECS to its owner PRN (best-effort from ecs_path, else the first
    # encrypted PRN) and fall the rest back to the public code.
    # Per-SVID ECS transport: RECSDecryption tags every candidate with its
    # PRN. When that is available the single-ECS guard below is not needed.
    _ecs_by_prn = {}
    for _c in ecs_candidates:
        if _c.get("prn") is not None:
            _ecs_by_prn.setdefault(int(_c["prn"]), []).append(_c)
    if _ecs_by_prn:
        _missing_ecs = [p for p in prns_with_ecs if p not in _ecs_by_prn]
        if _missing_ecs:
            _debug(f"No ECS decrypted for encrypted PRN(s) {_missing_ecs} (no RECS / key for "
                   f"their epoch): they fall back to the public code, not authenticated")
        prns_with_ecs = [p for p in prns_with_ecs if p in _ecs_by_prn]
        _debug(f"Per-PRN ECS available for {prns_with_ecs} "
               f"({ {p: len(v) for p, v in _ecs_by_prn.items()} } candidates)")
    if ecs_chips is not None and len(prns_with_ecs) > 1 and not _ecs_by_prn:
        ecs_svid = None
        if ecs_file:
            _tokens = {int(t) for t in Path(str(ecs_file)).stem.split("_") if t.isdigit()}
            _owners = [p for p in prns_with_ecs if p in _tokens]
            if len(_owners) == 1:
                ecs_svid = _owners[0]
        if ecs_svid is None:
            ecs_svid = prns_with_ecs[0]
        _debug(
            f"WARNING: a single ECS was loaded but {len(prns_with_ecs)} encrypted "
            f"PRNs were requested {prns_with_ecs}. The ECS is satellite-specific; "
            f"applying it ONLY to PRN {ecs_svid} (the rest fall back to the public "
            f"code and are NOT authenticated). Per-SVID ECS transport is pending "
            f"(single-ECS input)."
        )
        prns_with_ecs = [ecs_svid]
    
    # Process each PRN
    results_e1 = []   # Will be populated when E1 snapshots are provided
    results_e6b = []
    results_e6c = []
    correlation_profiles = {}  # Store power profiles for plotting
    
    _t_e6_stage = _time.perf_counter()
    for prn in prns:
        _t_prn = _time.perf_counter()
        _debug(f"Processing PRN {prn} (E6B/E6C PRN {prn})")
        
        # ─────────────────────────────────────────────────────────────────
        # E6B CORRELATION  (perform_acquisition → CAF 2D)
        # ─────────────────────────────────────────────────────────────────
        try:
            e6b_chips = load_e6b_chips(prn)

            # --- Coarse acquisition (full Doppler grid) ---
            acq_e6b = perform_acquisition(
                signal_rx=iq_full,
                replica_chips=e6b_chips,
                fs_hz=fs_hz,
                doppler_bins=_coarse_doppler_grid(prn, E6_CARRIER_HZ),
                chip_rate_hz=E6_CHIP_RATE_HZ,
                carrier_freq_hz=E6_CARRIER_HZ,
                nc_coherent=nc_coherent_e6,
                n_pdi=ni_periods_e6,
                exp_n_coh=exp_n_coh,
                pdi_method=pdi_method,
                correct_code_doppler=False,
                use_boc=False,
                save_all_cafs=save_all_cafs,
            )

            # Peak of caf_pdi → coarse (code-phase, Doppler)
            caf_pdi_abs = np.abs(acq_e6b.caf_pdi) if np.iscomplexobj(acq_e6b.caf_pdi) else acq_e6b.caf_pdi
            peak_2d = np.unravel_index(np.argmax(caf_pdi_abs), caf_pdi_abs.shape)
            coarse_doppler_hz = float(acq_e6b.doppler_bins[peak_2d[1]])
            _debug(f"  E6B PRN {prn}: Coarse peak cp={peak_2d[0]}, Fd={coarse_doppler_hz:.0f} Hz")

            # --- Fine Doppler search ---
            best_doppler_hz = coarse_doppler_hz
            best_acq_e6b = acq_e6b
            if fine_doppler_search:
                fine_bins = np.arange(
                    coarse_doppler_hz - fine_doppler_range_hz,
                    coarse_doppler_hz + fine_doppler_range_hz + 0.5,
                    1.0)
                acq_e6b_fine = perform_acquisition(
                    signal_rx=iq_full,
                    replica_chips=e6b_chips,
                    fs_hz=fs_hz,
                    doppler_bins=fine_bins,
                    chip_rate_hz=E6_CHIP_RATE_HZ,
                    carrier_freq_hz=E6_CARRIER_HZ,
                    nc_coherent=nc_coherent_e6,
                    n_pdi=ni_periods_e6,
                    exp_n_coh=exp_n_coh,
                    pdi_method=pdi_method,
                    correct_code_doppler=correct_code_doppler,
                    use_boc=False,
                    save_all_cafs=False,
                )
                pdi_fine = np.abs(acq_e6b_fine.caf_pdi) if np.iscomplexobj(acq_e6b_fine.caf_pdi) else acq_e6b_fine.caf_pdi
                peak_fine = np.unravel_index(np.argmax(pdi_fine), pdi_fine.shape)
                best_doppler_hz = float(acq_e6b_fine.doppler_bins[peak_fine[1]])
                best_acq_e6b = acq_e6b_fine
                _debug(f"  E6B PRN {prn}: Fine Doppler={best_doppler_hz:.1f} Hz")

            # Extract 1-D power profile at best Doppler column
            pdi_final = np.abs(best_acq_e6b.caf_pdi) if np.iscomplexobj(best_acq_e6b.caf_pdi) else best_acq_e6b.caf_pdi
            best_fd_idx = int(np.argmin(np.abs(best_acq_e6b.doppler_bins - best_doppler_hz)))
            power_e6b = pdi_final[:, best_fd_idx].astype(np.float64)

            # Complex CAF column for C/N0 estimation
            complex_caf_e6b = best_acq_e6b.caf_coh[:, best_fd_idx]

            # Peak analysis E6B - use first peak (LOS)
            max_idx_e6b = int(np.argmax(power_e6b))
            first_peak_idx_e6b = find_first_peak(power_e6b, threshold_ratio=0.7)

            if first_peak_idx_e6b < max_idx_e6b:
                peak_idx_e6b = first_peak_idx_e6b
                _debug(f"  E6B PRN {prn}: Using first peak at {first_peak_idx_e6b} (max at {max_idx_e6b})")
            else:
                peak_idx_e6b = max_idx_e6b

            peak_power_e6b = float(power_e6b[peak_idx_e6b])
            caf_peak_complex_e6b = complex_caf_e6b[peak_idx_e6b]

            idx_interp_e6b, peak_interp_e6b = interpolate_caf_peak_1d(power_e6b, mode=interpolation_mode, peak_idx=peak_idx_e6b)

            # PPSP calculation (within one code period)
            exclusion_width = int(fs_hz / E6_CHIP_RATE_HZ * ppsp_exclusion_chips)
            samples_per_code_e6 = int(fs_hz / E6_CHIP_RATE_HZ * E6_CODE_LENGTH_CHIPS)
            ppsp_db_e6b = calculate_ppsp_db(power_e6b, peak_idx_e6b, exclusion_width, samples_per_code=samples_per_code_e6)

            # SNR calculation
            noise_power_e6b = float(np.median(power_e6b))
            snr_like_e6b = peak_power_e6b / (noise_power_e6b + 1e-12)
            snr_output_db_e6b = 10.0 * math.log10(snr_like_e6b) if snr_like_e6b > 0 else float("-inf")

            # C/N0 estimation using Gonzalo-Salcedo method
            # caf_peak_complex_e6b comes from caf_coh, which perform_acquisition
            # resets every PDI block — so it is the peak of ONE coherent block,
            # NOT the ni_periods_e6-block NPDI sum. The estimator must therefore
            # be told ni=1; passing ni_periods_e6 biased C/N0 low by
            # ~10·log10(ni) (−13 dB for ni=20) and drove weak peaks to −inf
            # ("—" in the monitor). Same bug as the E1-B / E6-C paths.
            nscode_e6b = int(fs_hz / E6_CHIP_RATE_HZ * E6_CODE_LENGTH_CHIPS)
            cn0_dbhz_e6b = estimate_cn0_gonzalo_salcedo(
                signal_rx=iq_full,
                caf_peak_complex=caf_peak_complex_e6b,
                nscode=nscode_e6b,
                nc=nc_coherent_e6, ni=1, fs_hz=fs_hz,
                t_int_ref_ms=1.0
            )

            # Store correlation profile for plotting
            correlation_profiles[f"E6B_PRN{prn}"] = {
                "power": power_e6b,
                "fs_hz": fs_hz,
                "peak_idx": peak_idx_e6b,
            }

            results_e6b.append({
                "prn": prn,
                "signal": "E6B",
                "best_doppler_hz": best_doppler_hz,
                "peak_index": peak_idx_e6b,
                "peak_index_interp": idx_interp_e6b,
                "peak_power": peak_power_e6b,
                "peak_power_interp": peak_interp_e6b,
                "ppsp_db": ppsp_db_e6b,
                "snr_like": snr_like_e6b,
                "snr_output_db": snr_output_db_e6b,
                "cn0_dbhz": cn0_dbhz_e6b,
            })

            _debug(f"  E6B PRN {prn}: PPSP={ppsp_db_e6b:.2f} dB, SNR={snr_output_db_e6b:.2f} dB, C/N0={cn0_dbhz_e6b:.2f} dB-Hz, Doppler={best_doppler_hz:.1f} Hz")

        except Exception as e:
            _debug(f"Error processing E6B PRN {prn}: {e}")
            results_e6b.append({
                "prn": prn,
                "signal": "E6B",
                "error": str(e),
            })
        
        # ─────────────────────────────────────────────────────────────────
        # E6C CORRELATION  (perform_acquisition, Doppler from E6B)
        # ─────────────────────────────────────────────────────────────────
        try:
            _debug(f"  E6C PRN {prn}: prn in prns_with_ecs? {prn in prns_with_ecs}, ecs_chips loaded? {ecs_chips is not None}")

            # Per-PRN effective ECS + its GST epoch. When RECSDecryption supplied
            # several snapshot-epoch candidates (the SDR records ~+2-3 s after the
            # nominal timestamp, so the ECS for the nominal second is not in the
            # snapshot), pick the candidate that actually correlates for THIS sat.
            ecs_chips_eff = ecs_chips
            gst_recs_start_eff = gst_recs_start_s
            _sel_doppler = None
            # This PRN's own candidates when the decryption tagged them by PRN,
            # else the legacy (single-satellite) candidate list.
            _cands = _ecs_by_prn.get(prn, []) if _ecs_by_prn else ecs_candidates
            if prn in prns_with_ecs and _ecs_by_prn and len(_cands) == 1:
                _c0 = _cands[0]
                try:
                    ecs_chips_eff = load_ecs_from_hex(_c0["ecs_hex"])
                    gst_recs_start_eff = _c0.get("gst_recs_start_s")
                except Exception as _e_ecs:
                    _debug(f"  E6C PRN {prn}: could not load its ECS ({_e_ecs})")
                    ecs_chips_eff = None
            elif prn in prns_with_ecs and len(_cands) > 1:
                _seed = results_e6b[-1].get("best_doppler_hz", 0.0) if results_e6b else 0.0
                _chips_sel, _gst_sel, _off_sel, _ppsp_sel, _dopp_sel = _select_ecs_candidate(
                    iq_full, _cands, _seed, fs_hz, prn, _debug)
                if _chips_sel is not None:
                    ecs_chips_eff = _chips_sel
                    gst_recs_start_eff = _gst_sel
                    _sel_doppler = _dopp_sel  # precise ECS Doppler from the selection
                elif _ecs_by_prn:
                    ecs_chips_eff = None   # none of ITS candidates correlated

            # Determine which code to use for E6C correlation
            if prn in prns_with_ecs and ecs_chips_eff is not None:
                e6c_code = ecs_chips_eff
                e6c_mode = "encrypted (ECS)"
            else:
                if prn in prns_with_ecs and ecs_chips_eff is None:
                    _debug(f"  WARNING: PRN {prn} is in svid_encrypted but ECS not loaded! Using public code.")
                e6c_code = load_e6c_chips(prn)
                e6c_mode = "public"

            _debug(f"  E6C PRN {prn}: using {e6c_mode} code")

            # Full-window ECS correlation figure (ecs_correlation_PRN<n>.pdf/.tex in
            # the plots folder), as Figs. 6/7 of the ION GNSS+ 2026 paper.
            if ecs_figure and e6c_mode == "encrypted (ECS)":
                try:
                    from .correlation.ecs_correlation_plot import plot_ecs_full_correlation
                    try:
                        from utils.execution_context import get_execution_context
                        _ctx = get_execution_context()
                        _fig_dir = (_ctx.get_execution_results_dir("plots") if _ctx.get_execution_id()
                                    else get_results_subdir("plots"))
                    except ImportError:
                        _fig_dir = get_results_subdir("plots")
                    # the figure covers the WHOLE snapshot file, not only the window
                    # loaded for the correlation (start_sample / num_samples)
                    _iq_all = load_samples_sc16_window(str(iq_file_path), 0, -1)
                    plot_ecs_full_correlation(_iq_all, e6c_code, prn, _fig_dir, fs_hz=fs_hz, logger=_debug)
                    del _iq_all
                except Exception as _e:
                    _debug(f"  E6C PRN {prn}: ECS correlation figure failed: {_e}")

            # Doppler for E6C: seed from E6B, but the ECS is correlated as a single
            # 16 ms COHERENT block, so it is far more Doppler-sensitive than the
            # 1 ms non-coherent E6B (a ~40 Hz error over 16 ms ≈ 0.6 cycles → the
            # peak collapses). E6B's estimate wobbles tens of Hz with integration
            # length, so instead of blindly reusing it we run a small FINE Doppler
            # search for E6C itself (same band, around the E6B seed) and keep the
            # bin that maximises the ECS peak.
            e6b_result = results_e6b[-1] if results_e6b else {}
            # Prefer the precise Doppler found by the candidate selection (the ECS
            # is far more Doppler-sensitive than E6B's coarse estimate). This lets
            # the E6C correlation use a SINGLE bin → no (20 Ms × N) CAF allocation.
            doppler_e6c = _sel_doppler if _sel_doppler is not None else e6b_result.get("best_doppler_hz", 0.0)

            # ACAS code-phase assist (E6C only): predicted position is
            # relative to the loaded IQ, so subtract start_sample. The
            # UncertaintyModule's tau_mid_ms (midpoint of the propagation-
            # delay bound for the orbit class) centers the window: without it
            # the time-only prediction is systematically EARLY by the full
            # propagation delay (57-106 ms for E14/E18).
            cp_est_e6c = 0
            ns_acq_e6c = 0
            e6c_window_mode = "full"
            if (
                e6c_mode == "encrypted (ECS)"
                and snapshot_gst_sec is not None
                and gst_recs_start_eff is not None
                and total_uncertainty_ms
                and float(total_uncertainty_ms) > 0
            ):
                delta_t = float(gst_recs_start_eff) - float(snapshot_gst_sec)
                _tau_mid_applied = False
                _tau_prn = predicted_tau_ms.get(prn, predicted_tau_ms.get(str(prn)))
                if _tau_prn is not None and not gst_is_calibrated_override:
                    # Exact per-satellite propagation + satellite clock from the
                    # ephemerides: the window only has to absorb the receiver /
                    # recording-start uncertainty (still ± total_uncertainty).
                    delta_t += float(_tau_prn) * 1e-3
                    _tau_mid_applied = True
                    _debug(f"  E6C PRN {prn}: per-PRN τ from ephemerides = {float(_tau_prn):.2f} ms "
                           f"(orbit-class τ_mid would be {tau_mid_ms})")
                elif tau_mid_ms and not gst_is_calibrated_override:
                    try:
                        delta_t += float(tau_mid_ms) * 1e-3
                        _tau_mid_applied = True
                    except (TypeError, ValueError):
                        pass
                abs_sample = int(delta_t * fs_hz)
                predicted = abs_sample - int(start_sample)
                if 0 <= predicted < iq_full.size:
                    _half_win = int(float(total_uncertainty_ms) * 1e-3 * fs_hz)
                    # perform_acquisition anchors cp_est at the window START and
                    # only ns_acq - ns_seq lags are fully-overlapped candidates,
                    # so: (a) when τ_mid centered the prediction, start the
                    # window half a budget EARLY to actually cover ±total;
                    # (b) grow the window by one ECS length so the declared
                    # ±total span is searched end to end.
                    _ns_seq_ecs = int(
                        float(g.get("recs_length") or 16) * 1e-3 * fs_hz)
                    if _tau_mid_applied:
                        cp_est_e6c = max(0, predicted - _half_win)
                    else:
                        # Legacy semantics: time-only (early) prediction with a
                        # forward window [prediction, prediction + 2·total].
                        cp_est_e6c = predicted
                    ns_acq_e6c = 2 * _half_win + _ns_seq_ecs
                    e6c_window_mode = "acas"
                    _debug(
                        f"  E6C PRN {prn}: ACAS assist Δt={delta_t:.6f}s "
                        f"(τ_mid={'applied' if _tau_mid_applied else 'off'}) "
                        f"abs_sample={abs_sample} start_sample={start_sample} → "
                        f"window [{cp_est_e6c}, {cp_est_e6c + ns_acq_e6c}) "
                        f"(±{float(total_uncertainty_ms):.1f} ms + ECS)"
                    )
                else:
                    _debug(
                        f"  E6C PRN {prn}: ACAS prediction {predicted} outside loaded IQ "
                        f"[0, {iq_full.size}); falling back to full-window search"
                    )

            # The ECS must scan the WHOLE snapshot whenever ACAS cannot localise it
            # (no uncertainty, or the +2-3 s snapshot-epoch offset pushes the
            # predicted position outside the loaded second). Without this,
            # perform_acquisition defaults to a single 16 ms replica length and
            # misses the peak even when the correct ECS is present.
            if e6c_mode == "encrypted (ECS)" and ns_acq_e6c == 0:
                cp_est_e6c = 0
                ns_acq_e6c = int(iq_full.size)
                _debug(f"  E6C PRN {prn}: ECS full-window search (ns_acq={ns_acq_e6c})")

            # The encrypted ECS is a single APERIODIC 16 ms sequence → one
            # coherent correlation (n_pdi=1, nc=1). The ni_periods_e6 non-coherent
            # PDI is only valid for the periodic public code; applied to the
            # aperiodic ECS it sums 1 signal block + (N-1) noise blocks and smears
            # the peak (PPSP→0). Validated: n_pdi=1 → PPSP≈22 dB on dataset150626.
            _is_ecs = (e6c_mode == "encrypted (ECS)")
            _ncoh_e6c = 1 if _is_ecs else nc_coherent_e6
            _npdi_e6c = 1 if _is_ecs else ni_periods_e6

            # Fine Doppler grid for the ECS (only when we have an encrypted code
            # and fine search is enabled). Step ~5 Hz is well below the 16 ms
            # coherent bin width (~62 Hz) so the peak is not undersampled.
            if _is_ecs and fine_doppler_search:
                _e6c_bins = np.arange(doppler_e6c - fine_doppler_range_hz,
                                      doppler_e6c + fine_doppler_range_hz + 0.5, 5.0)
            else:
                _e6c_bins = np.array([doppler_e6c])

            acq_e6c = perform_acquisition(
                signal_rx=iq_full,
                replica_chips=e6c_code,
                fs_hz=fs_hz,
                doppler_bins=_e6c_bins,
                chip_rate_hz=E6_CHIP_RATE_HZ,
                carrier_freq_hz=E6_CARRIER_HZ,
                nc_coherent=_ncoh_e6c,
                n_pdi=_npdi_e6c,
                exp_n_coh=exp_n_coh,
                cp_est_ini=cp_est_e6c,
                ns_acq=ns_acq_e6c,
                pdi_method=pdi_method,
                correct_code_doppler=correct_code_doppler,
                use_boc=False,
                save_all_cafs=save_all_cafs,
            )

            # Pick the Doppler bin that maximises the ECS peak, then keep its
            # 1-D power profile / complex CAF column.
            pdi_e6c_2d = np.abs(acq_e6c.caf_pdi) if np.iscomplexobj(acq_e6c.caf_pdi) else acq_e6c.caf_pdi
            _best_fd_idx_e6c = int(np.argmax(np.max(pdi_e6c_2d, axis=0)))
            doppler_e6c = float(acq_e6c.doppler_bins[_best_fd_idx_e6c])
            if _e6c_bins.size > 1:
                _debug(f"  E6C PRN {prn}: fine Doppler search → {doppler_e6c:.1f} Hz "
                       f"(E6B seed {e6b_result.get('best_doppler_hz', 0.0):.1f} Hz)")
            power_e6c = pdi_e6c_2d[:, _best_fd_idx_e6c].astype(np.float64)
            complex_caf_e6c = acq_e6c.caf_coh[:, _best_fd_idx_e6c]

            # Peak analysis E6C
            max_idx_e6c = int(np.argmax(power_e6c))

            if e6c_mode == "encrypted (ECS)":
                peak_idx_e6c = max_idx_e6c
            else:
                first_peak_idx_e6c = find_first_peak(power_e6c, threshold_ratio=0.7)
                if first_peak_idx_e6c < max_idx_e6c:
                    peak_idx_e6c = first_peak_idx_e6c
                    _debug(f"  E6C PRN {prn}: Using first peak at {first_peak_idx_e6c} (max at {max_idx_e6c})")
                else:
                    peak_idx_e6c = max_idx_e6c

            peak_power_e6c = float(power_e6c[peak_idx_e6c])
            caf_peak_complex_e6c = complex_caf_e6c[peak_idx_e6c]

            idx_interp_e6c, peak_interp_e6c = interpolate_caf_peak_1d(power_e6c, mode=interpolation_mode, peak_idx=peak_idx_e6c)

            # PPSP
            exclusion_width = int(fs_hz / E6_CHIP_RATE_HZ * ppsp_exclusion_chips)
            samples_per_code_e6 = int(fs_hz / E6_CHIP_RATE_HZ * E6_CODE_LENGTH_CHIPS)
            if e6c_mode == "encrypted (ECS)":
                ppsp_db_e6c = calculate_ppsp_db(power_e6c, peak_idx_e6c, exclusion_width, samples_per_code=None)
            else:
                ppsp_db_e6c = calculate_ppsp_db(power_e6c, peak_idx_e6c, exclusion_width, samples_per_code=samples_per_code_e6)

            # SNR
            noise_power_e6c = float(np.median(power_e6c))
            snr_like_e6c = peak_power_e6c / (noise_power_e6c + 1e-12)
            snr_output_db_e6c = 10.0 * math.log10(snr_like_e6c) if snr_like_e6c > 0 else float("-inf")

            # C/N0
            nscode_e6c = int(fs_hz / E6_CHIP_RATE_HZ * len(e6c_code))
            # caf_peak_complex_e6c comes from caf_coh, which perform_acquisition
            # resets every PDI block — the peak is ONE coherent integration of
            # _ncoh_e6c periods regardless of the acquisition's n_pdi, so the
            # estimator must be told ni=1. Passing _npdi_e6c (= ni_periods_e6
            # for the public code) biased C/N0 by ~10·log10(ni) and drove weak
            # peaks to −inf; for the ECS _npdi_e6c was already 1 so that path
            # was unaffected.
            cn0_dbhz_e6c = estimate_cn0_gonzalo_salcedo(
                signal_rx=iq_full,
                caf_peak_complex=caf_peak_complex_e6c,
                nscode=nscode_e6c,
                nc=_ncoh_e6c, ni=1, fs_hz=fs_hz,
                t_int_ref_ms=1.0
            )

            # Same-band E6-B measured AT the ECS epoch (peak_index_at_e6c) — feeds
            # the "Range authentication (E6-C)" check (E6-C vs E6-B) in the runner.
            # The folded E6-B phase from the snapshot start is NOT epoch-comparable
            # to the late ECS peak (code drift between epochs swings up to ~430 m),
            # so E6-B is re-correlated with NPDI in a short window anchored just
            # before the ECS peak, at its own fine Doppler around the ECS's — the
            # measurement validated in scripts/verify_trimmed_ecs.py (δ ≈ 0 m).
            if e6c_mode == "encrypted (ECS)" and ppsp_db_e6c >= 5.0:
                try:
                    _abs_e6c = float(cp_est_e6c) + float(idx_interp_e6c)
                    _e6b_chips2 = load_e6b_chips(prn)
                    _ns_e6b = int(round(len(_e6b_chips2) * fs_hz / E6_CHIP_RATE_HZ))
                    _cp_b = max(0, int(_abs_e6c) - 2000)
                    # NPDI blocks that still fit in the loaded IQ after the anchor
                    # (the ECS peak can sit near the end of the snapshot).
                    _npdi_b = int(min(16, max(1, (iq_full.size - _cp_b - 8000) // _ns_e6b - 1)))
                    _acq_b = perform_acquisition(
                        signal_rx=iq_full,
                        replica_chips=_e6b_chips2,
                        fs_hz=fs_hz,
                        doppler_bins=np.arange(doppler_e6c - 120.0, doppler_e6c + 121.0, 5.0),
                        chip_rate_hz=E6_CHIP_RATE_HZ,
                        carrier_freq_hz=E6_CARRIER_HZ,
                        nc_coherent=1,
                        n_pdi=_npdi_b,
                        correct_code_doppler=True,
                        use_boc=False,
                        cp_est_ini=_cp_b,
                        ns_acq=_ns_e6b + 8000,
                    )
                    _pdi_b = np.abs(_acq_b.caf_pdi) if np.iscomplexobj(_acq_b.caf_pdi) else np.asarray(_acq_b.caf_pdi)
                    _fcol_b = int(np.argmax(_pdi_b.max(axis=0)))
                    _prof_b = _pdi_b[:, _fcol_b].astype(np.float64)
                    _pk_b = int(np.argmax(_prof_b))
                    _ppsp_b = calculate_ppsp_db(_prof_b, _pk_b, exclusion_width)
                    _idx_b, _ = interpolate_caf_peak_1d(_prof_b, mode=interpolation_mode, peak_idx=_pk_b)
                    if _ppsp_b >= 5.0 and results_e6b and results_e6b[-1].get("prn") == prn:
                        _cs_b = float(_cp_b) + float(_idx_b)
                        results_e6b[-1]["peak_index_at_e6c"] = _cs_b
                        results_e6b[-1]["ppsp_at_e6c_db"] = float(_ppsp_b)
                        results_e6b[-1]["doppler_at_e6c_hz"] = float(_acq_b.doppler_bins[_fcol_b])
                        _debug(f"  E6B PRN {prn} @ECS: cs={_cs_b:.2f} PPSP={_ppsp_b:.2f} dB "
                               f"fd={float(_acq_b.doppler_bins[_fcol_b]):+.0f} Hz (n_pdi={_npdi_b})")
                    else:
                        _debug(f"  E6B PRN {prn} @ECS: weak peak (PPSP={_ppsp_b:.2f} dB) — same-band check N/A")
                except Exception as _e_b:
                    _debug(f"  E6B PRN {prn} @ECS: re-correlation failed: {_e_b}")

            correlation_profiles[f"E6C_PRN{prn}"] = {
                "power": power_e6c,
                "fs_hz": fs_hz,
                "peak_idx": peak_idx_e6c,
                "mode": e6c_mode,
            }

            results_e6c.append({
                "prn": prn,
                "signal": "E6C",
                "mode": e6c_mode,
                "best_doppler_hz": doppler_e6c,
                "peak_index": peak_idx_e6c,
                "peak_index_interp": idx_interp_e6c,
                # ACAS window offset: the peak indices above are relative to the
                # loaded IQ but the search started at cp_est_e6c. The absolute
                # position (needed for the E1B range-rate propagation) is
                # cp_est + peak_index.
                "cp_est": int(cp_est_e6c),
                "abs_peak_index": float(cp_est_e6c) + float(idx_interp_e6c),
                # Search-window audit trail: WHERE the ECS was allowed to appear.
                # This bound is the strength of the range-authentication verdict
                # ("detected within ±ε of the prediction" vs "found somewhere").
                "window_used_samples": int(ns_acq_e6c),
                "window_mode": e6c_window_mode,
                "peak_power": peak_power_e6c,
                "peak_power_interp": peak_interp_e6c,
                "ppsp_db": ppsp_db_e6c,
                "snr_like": snr_like_e6c,
                "snr_output_db": snr_output_db_e6c,
                "cn0_dbhz": cn0_dbhz_e6c,
            })

            _debug(f"  E6C PRN {prn} ({e6c_mode}): PPSP={ppsp_db_e6c:.2f} dB, SNR={snr_output_db_e6c:.2f} dB, C/N0={cn0_dbhz_e6c:.2f} dB-Hz")

        except Exception as e:
            _debug(f"Error processing E6C PRN {prn}: {e}")
            results_e6c.append({
                "prn": prn,
                "signal": "E6C",
                "error": str(e),
            })
        _debug(f"  PRN {prn}: E6 stage done in {_time.perf_counter() - _t_prn:.1f} s")

    _debug(f"E6 stage (all {len(prns)} PRNs) took "
           f"{_time.perf_counter() - _t_e6_stage:.1f} s")

    # ─────────────────────────────────────────────────────────────────────────
    # E1B CORRELATION  (perform_acquisition + BOC(1,1), auxiliary signal)
    # ─────────────────────────────────────────────────────────────────────────
    _t_e1_stage = _time.perf_counter()
    if iq_full_e1 is not None and iq_full_e1.size > 0:
        _debug("Processing E1B correlation...")

        for prn in prns:
            try:
                e1b_chips = load_e1b_chips(prn)

                # --- Coarse acquisition E1B (full Doppler grid, BOC) ---
                acq_e1b = perform_acquisition(
                    signal_rx=iq_full_e1,
                    replica_chips=e1b_chips,
                    fs_hz=fs_hz_e1,
                    doppler_bins=_coarse_doppler_grid(prn, E1_CARRIER_HZ),
                    chip_rate_hz=E1_CHIP_RATE_HZ,
                    carrier_freq_hz=E1_CARRIER_HZ,
                    nc_coherent=nc_coherent_aux,
                    n_pdi=ni_periods_aux,
                    exp_n_coh=exp_n_coh,
                    pdi_method=pdi_method,
                    correct_code_doppler=False,
                    use_boc=True,
                    save_all_cafs=save_all_cafs,
                )

                pdi_e1b_abs = np.abs(acq_e1b.caf_pdi) if np.iscomplexobj(acq_e1b.caf_pdi) else acq_e1b.caf_pdi
                peak_2d_e1b = np.unravel_index(np.argmax(pdi_e1b_abs), pdi_e1b_abs.shape)
                coarse_doppler_e1b = float(acq_e1b.doppler_bins[peak_2d_e1b[1]])
                _debug(f"  E1B PRN {prn}: Coarse peak cp={peak_2d_e1b[0]}, Fd={coarse_doppler_e1b:.0f} Hz")

                # --- Fine Doppler search for E1B ---
                best_doppler_e1b = coarse_doppler_e1b
                best_acq_e1b = acq_e1b
                if fine_doppler_search:
                    fine_bins_e1 = np.arange(
                        coarse_doppler_e1b - fine_doppler_range_hz,
                        coarse_doppler_e1b + fine_doppler_range_hz + 0.5,
                        1.0)
                    acq_e1b_fine = perform_acquisition(
                        signal_rx=iq_full_e1,
                        replica_chips=e1b_chips,
                        fs_hz=fs_hz_e1,
                        doppler_bins=fine_bins_e1,
                        chip_rate_hz=E1_CHIP_RATE_HZ,
                        carrier_freq_hz=E1_CARRIER_HZ,
                        nc_coherent=nc_coherent_aux,
                        n_pdi=ni_periods_aux,
                        exp_n_coh=exp_n_coh,
                        pdi_method=pdi_method,
                        correct_code_doppler=correct_code_doppler,
                        use_boc=True,
                        save_all_cafs=False,
                    )
                    pdi_fine_e1 = np.abs(acq_e1b_fine.caf_pdi) if np.iscomplexobj(acq_e1b_fine.caf_pdi) else acq_e1b_fine.caf_pdi
                    peak_fine_e1 = np.unravel_index(np.argmax(pdi_fine_e1), pdi_fine_e1.shape)
                    best_doppler_e1b = float(acq_e1b_fine.doppler_bins[peak_fine_e1[1]])
                    best_acq_e1b = acq_e1b_fine
                    _debug(f"  E1B PRN {prn}: Fine Doppler={best_doppler_e1b:.1f} Hz")

                # Extract 1-D power profile at best Doppler column
                pdi_e1b_final = np.abs(best_acq_e1b.caf_pdi) if np.iscomplexobj(best_acq_e1b.caf_pdi) else best_acq_e1b.caf_pdi
                best_fd_idx_e1 = int(np.argmin(np.abs(best_acq_e1b.doppler_bins - best_doppler_e1b)))
                power_e1b = pdi_e1b_final[:, best_fd_idx_e1].astype(np.float64)
                complex_caf_e1b = best_acq_e1b.caf_coh[:, best_fd_idx_e1]

                # Peak analysis E1B — use max peak for best code-phase accuracy
                max_idx_e1b = int(np.argmax(power_e1b))
                peak_idx_e1b = max_idx_e1b
                samples_per_code_e1 = int(fs_hz_e1 / E1_CHIP_RATE_HZ * E1_CODE_LENGTH_CHIPS)
                _debug(f"  E1B PRN {prn}: Using max peak at {max_idx_e1b} (phase mod {samples_per_code_e1}={max_idx_e1b % samples_per_code_e1})")

                # Also store first_peak for multipath / LOS analysis
                first_peak_idx_e1b = find_first_peak(power_e1b, threshold_ratio=0.7)
                if first_peak_idx_e1b < max_idx_e1b:
                    _debug(f"  E1B PRN {prn}: First peak at {first_peak_idx_e1b} (phase={first_peak_idx_e1b % samples_per_code_e1})")

                peak_power_e1b = float(power_e1b[peak_idx_e1b])
                caf_peak_complex_e1b = complex_caf_e1b[peak_idx_e1b]

                idx_interp_e1b, peak_interp_e1b = interpolate_caf_peak_1d(power_e1b, mode=interpolation_mode, peak_idx=peak_idx_e1b)

                # ── Same-period matching ──────────────────────────────────
                idx_interp_e1b_matched = idx_interp_e1b
                e6c_matched_period = None

                e6c_result_for_prn = None
                for _r in results_e6c:
                    if (_r.get("prn") == prn
                            and "error" not in _r
                            and "public" not in _r.get("mode", "").lower()):
                        e6c_result_for_prn = _r
                        break

                if e6c_result_for_prn is not None:
                    e6c_peak_idx = e6c_result_for_prn.get(
                        "peak_index_interp",
                        e6c_result_for_prn.get("peak_index", 0))
                    samples_per_period_e1b = (
                        fs_hz_e1 / E1_CHIP_RATE_HZ * E1_CODE_LENGTH_CHIPS)  # 80000 @20MHz
                    # Absolute E6C/ECS position in the loaded IQ window: the E6C
                    # peak index is relative to the ACAS search window (cp_est).
                    cp_est_e6c_abs = float(e6c_result_for_prn.get("cp_est", 0) or 0)
                    a_e6c = cp_est_e6c_abs + e6c_peak_idx

                    if correct_range_rate:
                        # ── Range-rate (code-Doppler) propagation ──────────────
                        # E1B is measured near the snapshot start (idx_interp_e1b),
                        # the ECS at a_e6c (possibly hundreds of ms later). Over that
                        # gap the code phase drifts by the satellite range rate. The
                        # drift in samples is band-independent (geometric):
                        #   dphi = (f_d / f_carrier) * dt_samples   [tau decreases
                        #   over time for positive Doppler]. We propagate the E1B
                        #   code phase to the E6C epoch so the authenticator compares
                        #   both at the SAME instant. Result is expressed in the same
                        #   (window-relative) reference as the E6C peak it consumes.
                        dt_samples = a_e6c - idx_interp_e1b
                        drift_e1 = (best_doppler_e1b / E1_CARRIER_HZ) * dt_samples
                        phi_e1_at_e6c = idx_interp_e1b - drift_e1
                        idx_interp_e1b_matched = (
                            (phi_e1_at_e6c - cp_est_e6c_abs) % samples_per_period_e1b)
                        e6c_matched_period = int(a_e6c // samples_per_period_e1b)
                        _debug(
                            f"  E1B PRN {prn}: range-rate match → E6C abs {a_e6c:.1f} "
                            f"(dt={dt_samples / fs_hz_e1 * 1e3:.1f} ms), E1 code drift="
                            f"{drift_e1:.2f} smp, E1B phase @E6C epoch="
                            f"{idx_interp_e1b_matched:.2f} (raw {idx_interp_e1b:.2f})")
                    else:
                        # Legacy same-period projection (no temporal propagation);
                        # kept for backward compatibility / ablation.
                        spp = int(round(samples_per_period_e1b))
                        target_period = int(e6c_peak_idx * (fs_hz_e1 / fs_hz)) // spp
                        p_start = target_period * spp
                        p_end = min(p_start + spp, len(power_e1b))
                        if p_end > p_start:
                            local_max = p_start + int(np.argmax(power_e1b[p_start:p_end]))
                            idx_interp_e1b_matched, _ = interpolate_caf_peak_1d(
                                power_e1b, mode=interpolation_mode, peak_idx=local_max)
                            e6c_matched_period = target_period

                # PPSP
                exclusion_width_e1 = int(ppsp_exclusion_chips * (fs_hz_e1 / E1_CHIP_RATE_HZ))
                ppsp_db_e1b = calculate_ppsp_db(power_e1b, peak_idx_e1b, exclusion_width_e1, samples_per_code=samples_per_code_e1)

                # SNR
                noise_power_e1b = float(np.median(power_e1b))
                snr_like_e1b = peak_power_e1b / (noise_power_e1b + 1e-12)
                snr_output_db_e1b = 10.0 * math.log10(snr_like_e1b) if snr_like_e1b > 0 else float("-inf")

                # C/N0
                # caf_peak_complex_e1b comes from caf_coh, which perform_acquisition
                # resets every PDI block (signal_processing ~L666) — so it is the
                # peak of ONE coherent period, NOT the ni_periods_aux-block NPDI sum.
                # The estimator must therefore be told ni=1 (a single coherent
                # integration); passing ni_periods_aux biased C/N0 low (~-10 dB for
                # ni=10), the same bug as the E6-C path. Verified vs first-principles
                # (SNR_coh/Tcoh ≈ 45 dB-Hz, consistent with E6-C).
                nscode_e1b = int(fs_hz_e1 / E1_CHIP_RATE_HZ * E1_CODE_LENGTH_CHIPS)
                cn0_dbhz_e1b = estimate_cn0_gonzalo_salcedo(
                    signal_rx=iq_full_e1,
                    caf_peak_complex=caf_peak_complex_e1b,
                    nscode=nscode_e1b,
                    nc=nc_coherent_aux, ni=1, fs_hz=fs_hz_e1,
                    t_int_ref_ms=1.0
                )

                correlation_profiles[f"E1B_PRN{prn}"] = {
                    "power": power_e1b,
                    "fs_hz": fs_hz_e1,
                    "peak_idx": peak_idx_e1b,
                }

                results_e1.append({
                    "prn": prn,
                    "signal": "E1B",
                    "best_doppler_hz": best_doppler_e1b,
                    "peak_index": peak_idx_e1b,
                    "peak_index_interp": idx_interp_e1b,
                    "peak_index_interp_matched": idx_interp_e1b_matched,
                    "e6c_matched_period": e6c_matched_period,
                    "peak_power": peak_power_e1b,
                    "peak_power_interp": peak_interp_e1b,
                    "ppsp_db": ppsp_db_e1b,
                    "snr_like": snr_like_e1b,
                    "snr_output_db": snr_output_db_e1b,
                    "cn0_dbhz": cn0_dbhz_e1b,
                })

                _debug(f"  E1B PRN {prn}: PPSP={ppsp_db_e1b:.2f} dB, SNR={snr_output_db_e1b:.2f} dB, C/N0={cn0_dbhz_e1b:.2f} dB-Hz, Doppler={best_doppler_e1b:.1f} Hz")

            except Exception as e:
                _debug(f"Error processing E1B PRN {prn}: {e}")
                results_e1.append({
                    "prn": prn,
                    "signal": "E1B",
                    "error": str(e),
                })
    
    # ═══════════════════════════════════════════════════════════════════════════
    # Combine results and generate plot
    # ═══════════════════════════════════════════════════════════════════════════
    _debug(f"E1 stage took {_time.perf_counter() - _t_e1_stage:.1f} s")
    all_results = results_e1 + results_e6b + results_e6c
    
    # Build RECS info for the plot
    recs_info = {}
    if ecs_file:
        recs_info["ecs_path"] = ecs_file
        recs_info["source"] = "Local file"
    
    # Generate and save the correlation plot.
    # The report is a full HTML + kaleido (headless Chrome) export of every CAF;
    # on a live monitor run nobody reads it and the browser export is guarded by
    # a 120 s-per-image timeout, so `generate_plots: false` skips the whole
    # stage. Default True keeps the standalone/GUI behaviour unchanged.
    generate_plots = bool(data.get("generate_plots", True))
    if generate_plots:
        _t_plot = _time.perf_counter()
        plot_path = save_correlation_plot(
            results=all_results,
            iq_file_path=str(iq_file_path),
            correlation_profiles=correlation_profiles,
            fs_hz=fs_hz,
            recs_info=recs_info,
            ni_periods_e6=ni_periods_e6,
            ni_periods_aux=ni_periods_aux,
        )
        _debug(f"Correlation report written in {_time.perf_counter() - _t_plot:.1f} s")
    else:
        plot_path = None
        _debug("generate_plots=false -> correlation report skipped")
    
    # Separate E1 and E6 results for SatelliteAuthenticator
    e6_all_results = results_e6b + results_e6c
    
    return {
        "success": True,
        "results": all_results,
        "e1_results": results_e1,
        "e6_results": e6_all_results,
        "sample_rate_hz": fs_hz,
        "correlation_profiles": correlation_profiles,
        "plot_path": plot_path,
        "parameters": {
            "fs_hz": fs_hz,
            "doppler_min_hz": doppler_min,
            "doppler_max_hz": doppler_max,
            "doppler_step_hz": doppler_step,
            "interpolation_mode": interpolation_mode,
            "ppsp_exclusion_chips": ppsp_exclusion_chips,
        },
    }


############################################ PIPELINE EXECUTION (CONTRACT 1.0) ############################################

def _resolve_prn_list(prn_str: str, almanac_visible) -> str:
    """Resolve "auto"/empty PRN strings to a comma-separated list using the
    almanac visible-satellite list. Falls back to all 36 Galileo PRNs."""
    if prn_str and prn_str.strip().lower() not in ("", "auto"):
        return prn_str
    visible = almanac_visible or []
    if visible:
        import re as _re
        prns = []
        for sv in visible:
            m = _re.match(r'E?(\d+)', str(sv.get('id', '')))
            if m:
                prns.append(int(m.group(1)))
        if prns:
            return ",".join(str(p) for p in prns)
    return ",".join(str(p) for p in range(1, 37))


def run_pipeline(
    config: Optional[Mapping[str, Any]] = None,
    inputs: Optional[Mapping[str, Any]] = None,
    globals: Optional[Mapping[str, Any]] = None,
    logger=print,
) -> Dict[str, Any]:
    """Schema-driven entry point.
    consumes: almanac_visible_satellites, ecs_hex, ecs_path, sample_rate_hz,
              snapshot_path_e1, snapshot_path_e6,
              snapshot_gst_sec, gst_recs_start_s, total_uncertainty_ms
              (svid_to_search, svid_encrypted, auxiliary_mode, rf_input_path_*
               come from globals)
    produces: correlation_results
    artifacts: plot (auto_open)
    """
    # All consumes/globals -> value resolution (and the conflict checks) live in
    # `_run_pipeline_legacy`, which reads the dicts directly, so the schema
    # `consumes` is the single source of truth (no duplicated parameter list).
    raw = _run_pipeline_legacy(config=config, inputs=inputs, globals=globals)

    correlation_results = {
        "e1_results": raw.get("e1_results", []),
        "e6_results": raw.get("e6_results", []),
        "sample_rate_hz": raw.get("sample_rate_hz"),
        "correlation_profiles": raw.get("correlation_profiles", {}),
    }
    plot_path = raw.get("plot_path")
    # Persist the measurements (not the CAF profiles) so the PVT / APL can be
    # re-run offline on this execution without repeating the correlation.
    # Non-finite values are exported as null (RFC 8259 has no Infinity/NaN). In
    # practice this only concerns cn0_dbhz, when the estimator has no finite
    # result; the in-memory value stays -inf. null means "C/N0 not estimable",
    # not 0 dB-Hz and not "no signal" (see ppsp_db / snr_output_db).
    try:
        from utils.execution_context import get_execution_context
        from utils.io_helpers import json_safe
        _ctx = get_execution_context()
        if _ctx.get_execution_id():
            _out = Path(_ctx.get_execution_results_dir()) / "correlation_results.json"
            with open(_out, "w", encoding="utf-8") as _f:
                json.dump(json_safe({k: v for k, v in correlation_results.items()
                                     if k != "correlation_profiles"}),
                          _f, indent=1, default=str, allow_nan=False)
            _debug(f"Correlation results saved to: {_out}")
    except Exception as _exc:
        _debug(f"Could not save correlation_results.json (non-fatal): {_exc}")
    return {
        "outputs": {
            "correlation_results": correlation_results,
        },
        "artifacts": {"plot": plot_path} if plot_path else {},
        "summary": {
            "success": raw.get("success"),
            "e1_count": len(correlation_results["e1_results"]),
            "e6_count": len(correlation_results["e6_results"]),
        },
        "data": raw,
    }


run_pipeline.__contract_version__ = "1.0"
