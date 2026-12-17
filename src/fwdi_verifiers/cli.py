"""Offline CLI for `fwdi-verifiers` (`fwdi-verifiers bench info|verify-decontam|manifest`)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any

from fwdi_verifiers import __version__
from fwdi_verifiers.bench.enterprise_bench import BENCH_VERSION, INTERNATIONAL_VERSION, benchmark_manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fwdi-verifiers",
        description="Apache-2.0 Forward Verifiers SDK and Forward-EnterpriseBench verification CLI.",
    )
    parser.add_argument("--version", action="version", version=f"fwdi-verifiers {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    p_bench = sub.add_parser("bench", help="Inspect and verify Forward-EnterpriseBench")
    p_bench.add_argument("--suite-version", choices=[BENCH_VERSION, INTERNATIONAL_VERSION], default=BENCH_VERSION)
    bench_sub = p_bench.add_subparsers(dest="action", required=True)
    bench_sub.add_parser("info", help="Print Forward-EnterpriseBench summary")
    bench_sub.add_parser("manifest", help="Print full content-addressed SHA-256 manifest")
    bench_sub.add_parser("verify-decontam", help="Verify zero 13-gram overlap between train and held-out splits")
    return parser


def run_cli(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    manifest = benchmark_manifest(version=args.suite_version)
    if args.command == "bench":
        if args.action == "info":
            return {
                "benchmark": manifest["benchmark"],
                "version": manifest["version"],
                "heldOutTestTasks": manifest["heldOutTestTasks"],
                "trainTasks": manifest["trainTasks"],
                "packs": {slug: meta["taskCount"] for slug, meta in manifest["packs"].items()},
            }
        if args.action == "manifest":
            return manifest
        if args.action == "verify-decontam":
            return {
                "decontaminationNgram": manifest["decontaminationNgram"],
                "decontaminationPassed": manifest["decontaminationPassed"],
                "overlapCount": len(manifest["decontaminationOverlaps"]),
                "overlaps": manifest["decontaminationOverlaps"],
            }
    raise ValueError(f"Unhandled command: {args.command}")


def main(argv: Sequence[str] | None = None) -> int:
    try:
        result = run_cli(argv)
    except Exception as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
