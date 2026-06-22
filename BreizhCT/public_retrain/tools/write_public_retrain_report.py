#!/usr/bin/env python3
"""Write the aggregate strict public retrain report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load(path: Path) -> dict[str, object]:
    return json.loads(path.read_text()) if path.is_file() else {}


def write_public_retrain_report(output_root: Path) -> tuple[Path, Path]:
    output_root = output_root.resolve()
    reports = output_root / "reports"
    manifests = output_root / "manifests"
    target = _load(reports / "training_target_resolution_report.json")
    feature = _load(reports / "impact_feature_model_report.json")
    config = _load(reports / "config_diff_report.json")
    split = _load(manifests / "public_training_split_report.json")
    summary = {
        "mode": "public_retrain",
        "method_name": "BreizhCT-public-retrain",
        "not_official_checkpoint_reproduction": True,
        "center_d_missing": split.get("center_d_missing", True),
        "target_alignment": target.get("target_type_counts", {}),
        "feature_model": feature,
        "config_differences": config,
        "split": split,
        "known_limitations": [
            "This is not the official BreizhCT checkpoint reproduction.",
            "This is public-data retraining.",
            "Center D is missing unless a private/full official dataset is provided.",
            "Fallbacks make the run non-official even when explicitly allowed.",
        ],
    }
    json_path = reports / "breizhct_public_retrain_closer_to_official.json"
    md_path = reports / "breizhct_public_retrain_closer_to_official.md"
    reports.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True))
    lines = [
        "# BreizhCT Public Retrain Closer To Official",
        "",
        "This is not the official BreizhCT checkpoint reproduction.",
        "",
        "This is public-data retraining.",
        "",
        f"- Center D missing: `{str(summary['center_d_missing']).lower()}`",
        "",
        "## Target Alignment Source",
        "",
    ]
    counts = summary["target_alignment"]
    for key in ("impact_prealigned", "elastix_prealigned", "original_same_grid", "identity_fallback"):
        lines.append(f"- `{key}`: {counts.get(key, 0)}")
    lines.extend(
        [
            "",
            "## Feature Model",
            "",
            f"- requested: `{feature.get('requested_model', 'SAM2.1/Small_3_Layers.pt')}`",
            f"- resolved: `{feature.get('resolved_model', 'unknown')}`",
            f"- sha256: `{feature.get('sha256', 'unknown')}`",
            f"- fallback: `{str(feature.get('used_fallback', 'unknown')).lower()}`",
            "",
            "## Config Differences From Official",
            "",
            f"- official_deviation: `{str(config.get('official_deviation', 'unknown')).lower()}`",
            "- batch_size difference: see `config_diff_report.json`",
            "- patch_size difference: see `config_diff_report.json`",
            "- epochs difference: not changed by strict rewrite",
            "- loss difference: not changed by strict rewrite except explicit IMPACTSynth model path resolution",
            "- scheduler difference: not changed by strict rewrite",
            "",
            "## Split Details",
            "",
            f"- original_official_split_available: `{str(split.get('original_official_split_available', 'unknown')).lower()}`",
            f"- filtered_official_split_used: `{str(split.get('filtered_official_split_used', 'unknown')).lower()}`",
            f"- generated_split_used: `{str(split.get('generated_split_used', 'unknown')).lower()}`",
            "",
            "## Commands To Reproduce",
            "",
            "```bash",
            "bash public_retrain/scripts/00_audit_public_training_inputs.sh",
            "bash public_retrain/scripts/01_prepare_public_retrain_strict.sh",
            "bash public_retrain/scripts/02_cache_or_verify_impact_feature_model.sh",
            "bash public_retrain/scripts/03_run_public_preprocess_strict.sh",
            "bash public_retrain/scripts/04_train_phase1_fold.sh 0",
            "bash public_retrain/scripts/05_train_phase2_fold.sh 0 AB-TH",
            "```",
            "",
            "## Known Limitations",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in summary["known_limitations"])
    md_path.write_text("\n".join(lines) + "\n")
    return json_path, md_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_root", type=Path, default=Path("runs/public_training"))
    print(write_public_retrain_report(parser.parse_args().output_root)[1])


if __name__ == "__main__":
    main()
