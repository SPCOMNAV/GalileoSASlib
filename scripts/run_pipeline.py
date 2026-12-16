#!/usr/bin/env python
"""
run_pipeline.py
---------------
CLI for running the SAS pipeline without the Dash UI. Mirrors the four modes
the entry point in SASpipeline.py used to expose.

Usage:
    python scripts/run_pipeline.py                     Run with current config
    python scripts/run_pipeline.py <config.json>       Run from saved config
    python scripts/run_pipeline.py --list              List saved configs
    python scripts/run_pipeline.py --save [name]       Save current config
    python scripts/run_pipeline.py --help              Show this help
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

# Make the project root importable when invoked from anywhere.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules import MODULE_REGISTRY  # noqa: E402
from utils.pipeline import Pipeline, PipelineState  # noqa: E402
from utils.pipeline_configs import (  # noqa: E402
    list_saved_configs,
    save_current_config,
)
from SASpipeline import PIPELINE_ORDER  # noqa: E402


def _print_header(text: str) -> None:
    print("\n" + "=" * 60)
    print(text)
    print("=" * 60)


def _print_usage() -> None:
    print(__doc__)


def _print_results(state: PipelineState) -> None:
    _print_header("Pipeline Finished — Logs")
    for log in state.get_logs():
        print(log)
    print("\n" + "-" * 60)
    print("Results summary:")
    print("-" * 60)
    for block_id in PIPELINE_ORDER:
        if state.results.get(block_id):
            print(f"  [OK] {block_id}: has result")
        else:
            print(f"  -    {block_id}: no result (skipped or UI-only)")


def _list() -> None:
    _print_header("Saved Pipeline Configurations")
    configs = list_saved_configs()
    if not configs:
        print("\nNo saved configurations found in pipeline_configs/")
        return
    print(f"\nFound {len(configs)} configuration(s):\n")
    for cfg in configs:
        name = cfg.get("execution_name") or cfg.get("execution_id") or "unnamed"
        created = cfg.get("created_at", "Unknown")[:19]
        print(f"  {cfg['filename']}\n     Name: {name}\n     Created: {created}")
        if cfg.get("error"):
            print(f"     [!] Error: {cfg['error']}")
        print()


def _save(name: str | None) -> None:
    _print_header("Saving Current Configuration")
    filepath = save_current_config(PIPELINE_ORDER, name=name)
    print(f"\n[OK] Configuration saved to: {filepath}")


def main(argv: list[str]) -> int:
    # On Windows, redirected output uses the ANSI code page, which lacks some of
    # the characters in the logs: replace them instead of raising an error.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    if not argv:
        _print_header("SAS Pipeline — Running with current configuration")
        pipeline = Pipeline(MODULE_REGISTRY, PIPELINE_ORDER)
        state = pipeline.run_sync()
        _print_results(state)
        return 0

    head = argv[0]
    if head in ("--help", "-h"):
        _print_usage()
        return 0
    if head == "--list":
        _list()
        return 0
    if head == "--save":
        _save(argv[1] if len(argv) > 1 else None)
        return 0

    # Treat the argument as a saved-config path.
    config_path = head
    _print_header(f"SAS Pipeline — Running from: {config_path}")
    pipeline = Pipeline(MODULE_REGISTRY, PIPELINE_ORDER)
    try:
        state = pipeline.run_from_config(config_path, sync=True)
    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}\n\nAvailable configs:")
        for cfg in list_saved_configs()[:5]:
            print(f"  - {cfg['filename']}")
        return 1
    except Exception as e:
        print(f"\n[ERROR] Loading config: {e}")
        traceback.print_exc()
        return 1
    _print_results(state)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
