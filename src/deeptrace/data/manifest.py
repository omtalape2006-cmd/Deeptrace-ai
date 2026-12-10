"""Explicit annotations, integrity validation, grouping, and Phase 1 preprocessing."""

from collections import Counter
from dataclasses import asdict
from pathlib import Path
import json
import re

from ..common import (
    atomic_json,
    digest_json,
    fresh_directory,
    read_csv,
    write_csv,
    prepared_manifest_digest,
)
from ..pipeline import Config, PipelineError, file_hash, inspect_video, preprocess
from .splits import SPLITS, assign_splits, audit_splits

COLUMNS = [
    "video_id",
    "relative_path",
    "dataset",
    "dataset_version",
    "label",
    "label_source",
    "source_group_id",
    "identity_group_id",
    "sha256",
    "duration_s",
    "fps",
    "width",
    "height",
    "frame_count",
    "preprocessing_status",
    "error",
    "split",
    "connected_group_id",
    "sequence_path",
    "sequence_sha256",
    "prepared_manifest_sha256",
]
REQUIRED = {
    "video_id",
    "relative_path",
    "dataset",
    "label",
    "label_source",
    "source_group_id",
    "identity_group_id",
}


def prepare_dataset(
    annotations,
    video_root,
    provenance_path,
    output,
    config_path=None,
    allow_ungrouped=False,
):
    annotations, video_root = Path(annotations), Path(video_root).resolve()
    provenance = json.loads(Path(provenance_path).read_text())
    if not isinstance(provenance, dict):
        raise PipelineError("invalid_provenance", "Provenance must be a JSON object")
    if provenance.get("kind") not in ("research", "synthetic_software_test"):
        raise PipelineError(
            "invalid_provenance", "kind must be research or synthetic_software_test"
        )
    if (
        not provenance.get("annotation_source")
        or not provenance.get("usage_terms")
        or not provenance.get("dataset_version")
    ):
        raise PipelineError(
            "invalid_provenance",
            "annotation_source, usage_terms and dataset_version are required",
        )
    if (
        provenance["kind"] == "research"
        and provenance.get("labels_verified") is not True
    ):
        raise PipelineError(
            "unverified_labels",
            "Research annotations require explicit labels_verified=true attestation after checking official annotations",
        )
    raw = json.loads(Path(config_path).read_text()) if config_path else {}
    if not isinstance(raw, dict):
        raise PipelineError("invalid_config", "Dataset config must be a JSON object")
    if set(raw) - {"seed", "split_ratios", "preprocessing"}:
        raise PipelineError("invalid_config", "Unknown dataset configuration keys")
    config = Config(**raw.get("preprocessing", {})).validate()
    seed = raw.get("seed", 42)
    if type(seed) is not int:
        raise PipelineError("invalid_config", "seed must be an integer")
    ratios = raw.get("split_ratios", [0.6, 0.2, 0.2])
    rows = read_csv(annotations)
    if not rows or not REQUIRED <= set(rows[0]):
        raise PipelineError(
            "invalid_annotations", f"Nonempty CSV requires columns {sorted(REQUIRED)}"
        )
    out = fresh_directory(output)
    issues, manifest, ids, hashes = [], [], set(), {}

    def issue(row, code, message):
        row.update(preprocessing_status="invalid", error=code)
        issues.append(
            {"video_id": row.get("video_id"), "code": code, "message": message}
        )

    for original in sorted(rows, key=lambda row: row.get("video_id", "")):
        row = {k: (v or "").strip() for k, v in original.items() if k is not None}
        row.update(
            dataset_version=provenance["dataset_version"],
            preprocessing_status="pending",
            error="",
            split="",
            sequence_path="",
        )
        manifest.append(row)
        if (
            not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", row["video_id"])
            or row["video_id"] in ids
        ):
            issue(
                row,
                "invalid_video_id",
                "IDs must be unique, safe alphanumeric identifiers",
            )
            continue
        ids.add(row["video_id"])
        if (
            row["label"] not in ("0", "1")
            or not row["label_source"]
            or not row["dataset"]
        ):
            issue(
                row,
                "invalid_label",
                "Explicit annotation label 0/1, dataset and label_source required; no filename inference",
            )
            continue
        if (
            not (row["source_group_id"] or row["identity_group_id"])
            and not allow_ungrouped
        ):
            issue(
                row,
                "unknown_group",
                "Provide known source/identity group metadata or explicitly allow ungrouped videos",
            )
            continue
        relative = Path(row["relative_path"])
        path = (video_root / relative).resolve()
        if (
            not row["relative_path"]
            or relative.is_absolute()
            or not path.is_relative_to(video_root)
        ):
            issue(row, "invalid_path", "Video path must resolve within video_root")
            continue
        try:
            info = inspect_video(path, config)
            row.update(
                {
                    key: info[key]
                    for key in (
                        "sha256",
                        "duration_s",
                        "fps",
                        "width",
                        "height",
                        "frame_count",
                    )
                }
            )
        except (PipelineError, OSError, ValueError) as error:
            issue(row, getattr(error, "code", "read_error"), str(error))
            continue
        row["preprocessing_status"] = "readable"
        if row["sha256"] in hashes:
            previous = hashes[row["sha256"]]
            if row["label"] != previous["label"]:
                issue(
                    row,
                    "conflicting_duplicate_label",
                    "Identical bytes carry conflicting annotations",
                )
            else:
                row.update(
                    preprocessing_status="duplicate_excluded", error="exact_duplicate"
                )
        else:
            hashes[row["sha256"]] = row
    readable = [
        row
        for row in manifest
        if row["preprocessing_status"] in ("readable", "duplicate_excluded")
    ]
    valid = [row for row in readable if row["preprocessing_status"] == "readable"]
    mapping = {}
    if not issues:
        try:
            # Include duplicate annotation bridges when computing connected groups.
            mapping = assign_splits(readable, ratios, seed)
            for row in valid:
                row["split"], row["connected_group_id"] = mapping[row["video_id"]]
            for row in valid:
                prepared = out / "prepared" / row["video_id"]
                try:
                    preprocess(video_root / row["relative_path"], prepared, config)
                    row.update(
                        preprocessing_status="prepared",
                        sequence_path=str(prepared.relative_to(out) / "sequence.npz"),
                        sequence_sha256=file_hash(prepared / "sequence.npz"),
                        prepared_manifest_sha256=prepared_manifest_digest(
                            prepared / "manifest.json"
                        ),
                    )
                except (PipelineError, OSError, ValueError) as error:
                    issue(row, getattr(error, "code", "prepare_error"), str(error))
        except (PipelineError, OSError, ValueError) as error:
            issues.append(
                {"code": getattr(error, "code", "prepare_error"), "message": str(error)}
            )
    prepared_rows = [row for row in valid if row["preprocessing_status"] == "prepared"]
    audit = audit_splits(prepared_rows)
    empty = [
        split
        for split in SPLITS
        if not any(row["split"] == split for row in prepared_rows)
    ]
    if not issues and empty:
        issues.append(
            {
                "code": "empty_split",
                "message": f"Empty partitions after duplicate exclusions: {empty}",
            }
        )
    if not audit["passed"]:
        issues.append(
            {"code": "split_leakage", "message": "Connected-group audit failed"}
        )
    report = {
        "status": "rejected" if issues else "ready",
        "kind": provenance["kind"],
        "issues": issues,
        "label_mapping": (
            {"real": 0, "fake": 1}
            if provenance["kind"] == "research"
            else {"fixture_control": 0, "fixture_modified": 1}
        ),
        "total_annotations": len(rows),
        "prepared_videos": len(prepared_rows),
        "duplicates_excluded": sum(
            row["preprocessing_status"] == "duplicate_excluded" for row in manifest
        ),
        "class_distribution": dict(Counter(row["label"] for row in valid)),
        "split_integrity": audit,
        "warnings": [
            f"{split}: both classes are not represented"
            for split, counts in audit["class_distribution"].items()
            if len(counts) < 2
        ],
        "config": {
            "seed": seed,
            "split_ratios": ratios,
            "preprocessing": asdict(config),
            "allow_ungrouped": allow_ungrouped,
        },
        "annotation_sha256": file_hash(annotations),
        "provenance": provenance,
    }
    write_csv(out / "manifest.csv", manifest, COLUMNS)
    atomic_json(out / "quality_report.json", report)
    atomic_json(out / "provenance.json", provenance)
    atomic_json(out / "config.json", report["config"])
    (out / "quality_report.md").write_text(
        "# Dataset quality and split integrity\n\n"
        + f"Status: {report['status']}. Kind: {report['kind']}. Prepared: {len(prepared_rows)}. Duplicates excluded: {report['duplicates_excluded']}.\n\n"
        + "Known groups are connected before splitting. Missing identities and near duplicates remain unverified.\n\n```json\n"
        + json.dumps(report, indent=2)
        + "\n```\n"
    )
    if not issues:
        (out / "splits").mkdir()
        for split in SPLITS:
            write_csv(
                out / "splits" / f"{split}.csv",
                [row for row in prepared_rows if row["split"] == split],
                COLUMNS,
            )
        hashes = {
            f"splits/{split}.csv": file_hash(out / "splits" / f"{split}.csv")
            for split in SPLITS
        }
        hashes.update(
            {
                "manifest.csv": file_hash(out / "manifest.csv"),
                "config.json": file_hash(out / "config.json"),
                "provenance.json": file_hash(out / "provenance.json"),
            }
        )
        atomic_json(
            out / "bundle.json",
            {
                "format_version": 1,
                "kind": provenance["kind"],
                "files": hashes,
                "bundle_id": digest_json(hashes),
            },
        )
    return report


def load_bundle(path):
    root = Path(path)
    bundle = json.loads((root / "bundle.json").read_text())
    expected = {
        "manifest.csv",
        "config.json",
        "provenance.json",
        *(f"splits/{split}.csv" for split in SPLITS),
    }
    if set(bundle.get("files", {})) != expected or digest_json(
        bundle["files"]
    ) != bundle.get("bundle_id"):
        raise PipelineError("invalid_bundle", "Dataset bundle metadata is invalid")
    for name, checksum in bundle["files"].items():
        if file_hash(root / name) != checksum:
            raise PipelineError(
                "bundle_changed",
                f"Dataset artifact changed: {name}; prepare a new immutable bundle",
            )
    splits = {split: read_csv(root / "splits" / f"{split}.csv") for split in SPLITS}
    all_rows = [row for rows in splits.values() for row in rows]
    if (
        any(not splits[split] for split in SPLITS)
        or not audit_splits(all_rows)["passed"]
    ):
        raise PipelineError("invalid_bundle", "Empty or leaking dataset partitions")
    for split, rows in splits.items():
        if any(
            row["split"] != split
            or row["label"] not in ("0", "1")
            or row["preprocessing_status"] != "prepared"
            for row in rows
        ):
            raise PipelineError("invalid_bundle", "Invalid split rows or label mapping")
    return bundle, splits, json.loads((root / "config.json").read_text())
