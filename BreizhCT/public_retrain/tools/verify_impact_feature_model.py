#!/usr/bin/env python3
"""Verify the IMPACTSynth feature model path for strict public retraining."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_impact_feature_model(
    model_cache_root: Path,
    requested_model: str,
    fallback_model: str,
    allow_sam_fallback: bool,
    report_path: Path | None = None,
) -> dict[str, object]:
    model_cache_root = model_cache_root.resolve()
    allow_sam_fallback = allow_sam_fallback or os.environ.get("BREIZHCT_ALLOW_SAM_FALLBACK") == "1"
    requested_path = model_cache_root / requested_model
    fallback_path = model_cache_root / fallback_model
    used_fallback = False
    resolved = requested_model
    resolved_path = requested_path
    if not requested_path.is_file():
        if not allow_sam_fallback:
            if report_path is not None:
                report_path.parent.mkdir(parents=True, exist_ok=True)
                report_path.write_text(
                    json.dumps(
                        {
                            "requested_model": requested_model,
                            "resolved_model": "",
                            "used_fallback": False,
                            "error": "requested_model_missing_and_fallback_not_allowed",
                        },
                        indent=2,
                        sort_keys=True,
                    )
                )
            raise SystemExit(
                f"Missing requested IMPACTSynth feature model {requested_model}. "
                "Set --allow_sam_fallback or BREIZHCT_ALLOW_SAM_FALLBACK=1 only if you accept the public fallback."
            )
        if not fallback_path.is_file():
            raise SystemExit(f"Fallback model is also missing: {fallback_path}")
        used_fallback = True
        resolved = fallback_model
        resolved_path = fallback_path
    report = {
        "requested_model": requested_model,
        "resolved_model": resolved,
        "resolved_model_path": str(resolved_path),
        "used_fallback": used_fallback,
        "run_name_suffix": "sam_public_fallback" if used_fallback else "",
        "sha256": _sha256(resolved_path),
        "file_size": resolved_path.stat().st_size,
        "model_source": "public_sam_fallback_cache" if used_fallback else "official_requested_cache",
    }
    if report_path is None:
        report_path = model_cache_root / "feature_model_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True))
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_cache_root", type=Path, default=Path("runs/public_training/hf_cache"))
    parser.add_argument("--requested_model", default="SAM2.1/Small_3_Layers.pt")
    parser.add_argument("--fallback_model", default="SAM2.1/SAM2.1_Small.pt")
    parser.add_argument("--allow_sam_fallback", action="store_true")
    parser.add_argument("--report_path", type=Path, default=Path("runs/public_training/reports/impact_feature_model_report.json"))
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    print(
        json.dumps(
            verify_impact_feature_model(
                args.model_cache_root,
                args.requested_model,
                args.fallback_model,
                args.allow_sam_fallback,
                args.report_path,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
