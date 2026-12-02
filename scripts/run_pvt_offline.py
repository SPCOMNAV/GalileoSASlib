#!/usr/bin/env python
"""
run_pvt_offline.py
------------------
Re-run the PVT (+ APL) block on the measurements persisted by a previous
execution, without repeating the signal correlation.

    python scripts/run_pvt_offline.py <execution_id> [--rinex FILE] [--datetime ISO]

Reads ``executions/<execution_id>/correlation_results.json`` (written by
SignalCorrelation), the broadcast ephemerides (downloaded for the snapshot
epoch unless ``--rinex`` is given) and the current ``config_json/PVTComputation.json``;
then calls the same ``_run_pipeline_legacy`` the pipeline uses. The snapshot
epoch is taken from ``execution.json`` (ConfigInit.rf_input_path_e1 filename)
unless ``--datetime`` overrides it.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.Module_EphemeridesManagement import (  # noqa: E402
    download_broadcast_ephemerides_esa,
    download_broadcast_ephemerides_igs,
    parse_rinex_nav_galileo,
)
from modules.Module_PVTComputation import _run_pipeline_legacy  # noqa: E402
from utils.time_galileo import GalileoTime  # noqa: E402


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("execution_id")
    ap.add_argument("--rinex", help="local RINEX NAV file (skips the download)")
    ap.add_argument("--datetime", help="snapshot epoch ISO-8601 UTC (default: from execution.json)")
    args = ap.parse_args(argv)

    exe_dir = PROJECT_ROOT / "executions" / args.execution_id
    corr_path = exe_dir / "correlation_results.json"
    if not corr_path.exists():
        print(f"[ERROR] {corr_path} not found (SignalCorrelation persists it since Sep 2026)")
        return 1
    corr = json.loads(corr_path.read_text(encoding="utf-8"))

    target_dt = None
    if args.datetime:
        target_dt = datetime.fromisoformat(args.datetime.replace("Z", "+00:00"))
    else:
        exe = json.loads((exe_dir / "execution.json").read_text(encoding="utf-8"))
        cfg_init = exe.get("module_configs", exe.get("block_configs", {})).get("ConfigInit", {})
        for key in ("rf_input_path_e1", "rf_input_path_e6"):
            t = GalileoTime.from_snapshot_filename(cfg_init.get(key, "") or "")
            if t is not None:
                target_dt = t.to_datetime
                break
    if target_dt is None:
        print("[ERROR] could not determine the snapshot epoch; pass --datetime")
        return 1
    if target_dt.tzinfo is None:
        target_dt = target_dt.replace(tzinfo=timezone.utc)
    print(f"Execution {args.execution_id}: {len(corr.get('e1_results', []))} E1 / "
          f"{len(corr.get('e6_results', []))} E6 measurements, epoch {target_dt.isoformat()}")

    if args.rinex:
        eph_path = Path(args.rinex)
    else:
        eph_dir = exe_dir / "downloads" / "ephemerides"
        eph_path, err = download_broadcast_ephemerides_esa(target_dt, eph_dir)
        if not eph_path:
            print(f"ESA failed ({err}); trying IGS BKG …")
            eph_path, err = download_broadcast_ephemerides_igs(target_dt, eph_dir)
        if not eph_path:
            print(f"[ERROR] no ephemerides: {err}")
            return 1
    ephemerides = parse_rinex_nav_galileo(Path(eph_path))
    print(f"Ephemerides: {eph_path} ({len(ephemerides)} records)")

    eph_data = {"success": True, "target_datetime": target_dt.isoformat(),
                "ephemerides": ephemerides}
    res = _run_pipeline_legacy(correlation_results=corr, ephemerides_data=eph_data)

    print("\n" + "=" * 60)
    print(f"PVT: {res.get('pvt_status')}  sats={res.get('satellites_used')} "
          f"{['E%02d' % p for p in res.get('prn_list', [])]}")
    if res.get("success"):
        print(f"  lat {res['latitude_deg']:.6f}°  lon {res['longitude_deg']:.6f}°  "
              f"alt {res['altitude_m']:.1f} m   PDOP {res['PDOP']:.2f}  "
              f"RMS {res['rms_residual_m']:.2f} m  err vs ref {res.get('position_error_m')}")
        apl = res.get("apl") or {}
        if apl:
            print(f"  APL: {apl.get('apl_status')}")
        print(f"  map:  {res.get('map_file')}")
        print(f"  json: {res.get('json_output')}")
    else:
        print(f"  error: {res.get('error')}")
    return 0 if res.get("success") else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
