"""
utils/site.py
-------------
Deployment ("site") configuration — single source for every value that depends
on WHERE the platform runs (receiver location, active dataset, external
servers) rather than on the algorithm itself.

Nothing here is mandatory: with no ``site_config.json`` and no environment
variables the historical defaults apply, so an existing installation behaves
exactly as before. To move the platform to a new site, drop a
``site_config.json`` next to ``SASpipeline.py`` (see
``site_config.example.json``) or export the corresponding ``SASLIB_*``
environment variables — no code edits.

Resolution order (highest wins):
  1. Environment variable  ``SASLIB_<KEY_IN_UPPERCASE>``
  2. ``site_config.json`` at the repo root
  3. Built-in fallback (the value the code used to hardcode)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict

BASE_DIR = Path(__file__).resolve().parent.parent
SITE_CONFIG_PATH = BASE_DIR / "site_config.json"

_ENV_PREFIX = "SASLIB_"

# The values the codebase used to hardcode, kept as last-resort fallbacks so
# current deployments keep working with no site_config.json present.
_FALLBACKS: Dict[str, Any] = {
    "dataset_name": "datasetION",
    "reference_latitude": 41.5007,
    "reference_longitude": 2.1136,
    "reference_altitude_m": 146.0,
    "sas_server_base_url": "https://217.111.132.9:50567",
    # BladeRF recording station (Blade_UI backend) used by SnapshotRecording
    # in live mode. No default: set it in site_config.json or SASLIB_BLADERF_API_BASE_URL.
    "bladerf_api_base_url": "",
    "ssh_jump_host": "sps1.uab.cat",
    # No built-in PRN list: which satellites broadcast RECS changes over time
    # (more are being encrypted). Consumers fall back to the pipeline's
    # ConfigInit.svid_encrypted when this is not set (site_config.json /
    # SASLIB_RECS_CAPABLE_PRNS remain available as an explicit override).
    "recs_capable_prns": [],
    "monitor_host": "0.0.0.0",
    "monitor_port": 5173,
    # HTTP download timeouts (seconds). Split connect/read so a dead/unroutable
    # host fails fast on connect while a slow-but-alive transfer still completes.
    "http_connect_timeout_s": 8.0,
    "http_read_timeout_s": 60.0,
}


def _load_site_file() -> Dict[str, Any]:
    try:
        if SITE_CONFIG_PATH.exists():
            with open(SITE_CONFIG_PATH, encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                return data
            print(f"[site] WARNING: {SITE_CONFIG_PATH.name} is not a JSON "
                  f"object; ignoring it")
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[site] WARNING: could not read {SITE_CONFIG_PATH.name}: "
              f"{exc}; using built-in defaults")
    return {}


_SITE_FILE = _load_site_file()


def get(key: str, default: Any = None) -> Any:
    """Resolve a site value: env var > site_config.json > fallback."""
    env = os.environ.get(_ENV_PREFIX + key.upper())
    if env not in (None, ""):
        return env
    if key in _SITE_FILE:
        return _SITE_FILE[key]
    if default is not None:
        return default
    return _FALLBACKS.get(key)


def _as_prn_set(raw: Any) -> frozenset:
    """Accept a list of ints or a comma-separated string of PRN numbers."""
    items = raw.split(",") if isinstance(raw, str) else list(raw)
    out = set()
    for it in items:
        try:
            out.add(int(str(it).strip()))
        except (TypeError, ValueError):
            continue
    return frozenset(out)


# ── Resolved site values ─────────────────────────────────────────────────────

# Default dataset: only the fallback for data/results paths when a pipeline
# config does not specify explicit input/output paths.
DATASET_NAME: str = str(get("dataset_name"))

# Receiver/antenna reference location. Used as the DEFAULT when neither the
# module config nor the snapshot filename provides coordinates.
REFERENCE_LATITUDE: float = float(get("reference_latitude"))
REFERENCE_LONGITUDE: float = float(get("reference_longitude"))
REFERENCE_ALTITUDE_M: float = float(get("reference_altitude_m"))

# External Galileo SAS server (RECS/BGD/SLOG downloads).
SAS_SERVER_BASE_URL: str = str(get("sas_server_base_url")).rstrip("/")

# SSH jump host used to reach the SAS server when its access is IP-filtered.
SSH_JUMP_HOST: str = str(get("ssh_jump_host"))

# BladeRF recording station API (live snapshots). Block configs may override
# it with SnapshotRecording.api_base_url; empty there = use this value.
BLADERF_API_BASE_URL: str = str(get("bladerf_api_base_url")).rstrip("/")

# PRNs known to broadcast RECS (monitor UI flag). Placeholder until the
# availability can be derived from C/NAV or an external API.
RECS_CAPABLE_PRNS: frozenset = _as_prn_set(get("recs_capable_prns"))

# Monitor web front-end bind address.
MONITOR_HOST: str = str(get("monitor_host"))
MONITOR_PORT: int = int(get("monitor_port"))

# HTTP download timeouts. Kept short on connect so an unreachable server fails
# in a few seconds instead of hanging for the full request timeout.
HTTP_CONNECT_TIMEOUT_S: float = float(get("http_connect_timeout_s"))
HTTP_READ_TIMEOUT_S: float = float(get("http_read_timeout_s"))


def http_timeout(read: float | None = None):
    """Return a ``(connect, read)`` timeout tuple for ``requests``.

    ``connect`` is the short, site-wide connect timeout so unreachable hosts
    fail fast; ``read`` defaults to the site read timeout but callers may pass a
    longer per-request value (e.g. large file downloads).
    """
    return (HTTP_CONNECT_TIMEOUT_S,
            HTTP_READ_TIMEOUT_S if read is None else float(read))


__all__ = [
    "BASE_DIR",
    "SITE_CONFIG_PATH",
    "get",
    "DATASET_NAME",
    "REFERENCE_LATITUDE",
    "REFERENCE_LONGITUDE",
    "REFERENCE_ALTITUDE_M",
    "SAS_SERVER_BASE_URL",
    "SSH_JUMP_HOST",
    "BLADERF_API_BASE_URL",
    "RECS_CAPABLE_PRNS",
    "MONITOR_HOST",
    "MONITOR_PORT",
    "HTTP_CONNECT_TIMEOUT_S",
    "HTTP_READ_TIMEOUT_S",
    "http_timeout",
]
