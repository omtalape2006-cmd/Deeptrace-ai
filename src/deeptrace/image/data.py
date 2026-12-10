"""Explicit annotations, perceptual duplicate grouping and frozen image manifests."""

import csv
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

import cv2
import numpy as np

from .preprocessing import CLASSES, ImageError, Preprocessing, load_image, model_view


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def phash(image):
    gray = np.asarray(image.convert("L").resize((32, 32)), dtype=np.float32)
    low = cv2.dct(gray)[:8, :8].flatten()[1:]
    return sum(int(v > np.median(low)) << i for i, v in enumerate(low))


def prepare_manifest(
    annotations,
    image_root,
    provenance,
    output,
    seed=42,
    ratios=(0.6, 0.2, 0.2),
    near_distance=6,
    allow_ungrouped=False,
    policy=Preprocessing(),
):
    root = Path(image_root).resolve()
    out = Path(output)
    if out.exists():
        raise ImageError("Output already exists; choose a fresh dataset directory.")
    policy.validate()
    if len(ratios) != 3 or min(ratios) <= 0 or abs(sum(ratios) - 1) > 1e-8:
        raise ImageError("Three positive split ratios summing to one are required.")
    if type(near_distance) is not int or not 0 <= near_distance <= 16:
        raise ImageError("Near-duplicate distance must be an integer from 0 to 16.")
    prov = json.loads(Path(provenance).read_text())
    if (
        prov.get("kind") not in ("research", "software_fixture")
        or prov.get("labels_verified") is not True
    ):
        raise ImageError(
            "Explicit kind and labels_verified=true provenance attestation required."
        )
    if any(
        not prov.get(k)
        for k in ("dataset", "source_url", "license", "annotation_policy")
    ):
        raise ImageError(
            "Provenance needs dataset, source_url, license and annotation_policy."
        )
    with Path(annotations).open(newline="") as f:
        reader = csv.DictReader(f)
        if not {"sample_id", "relative_path", "label", "label_source"} <= set(
            reader.fieldnames or ()
        ):
            raise ImageError("Annotation CSV lacks required columns.")
        raw = list(reader)
    if not raw or len(raw) > 5000:
        raise ImageError(
            "Prepare 1–5000 samples per CPU pilot; near-duplicate search is quadratic."
        )
    ids = [r["sample_id"] for r in raw]
    if len(set(ids)) != len(ids) or any(not x.strip() for x in ids):
        raise ImageError("Sample IDs must be nonempty and unique.")
    rows, excluded, uncertain = [], [], []
    for item in sorted(raw, key=lambda r: r["sample_id"]):
        row = {k: (v or "").strip() for k, v in item.items() if k is not None}
        try:
            if row["label"] not in CLASSES or not row["label_source"]:
                raise ImageError(
                    "Unknown label or missing annotation source; no label inferred from filename."
                )
            if row.get("uncertain", "").lower() in ("true", "1", "yes"):
                raise ImageError("Annotation marked uncertain.")
            rel = Path(row["relative_path"])
            p = (root / rel).resolve()
            if (
                not row["relative_path"]
                or rel.is_absolute()
                or not p.is_relative_to(root)
            ):
                raise ImageError("Image path must stay within the image root.")
            if row.get("official_split") not in (None, "", "train"):
                raise ImageError(
                    "Pilot splitting accepts upstream training images only; official held-out data must stay held out."
                )
            image = load_image(p, policy)
            model_view(
                image, policy
            )  # Reject images that cannot satisfy safe model resizing.
            row.update(
                sha256=sha256(p),
                pixel_sha256=hashlib.sha256(
                    image.tobytes() + str(image.size).encode()
                ).hexdigest(),
                phash=f"{phash(image):016x}",
                width=image.width,
                height=image.height,
            )
            if not row.get("source_group") and not row.get("identity_group"):
                uncertain.append(
                    {
                        "sample_id": row["sample_id"],
                        "reason": "No source/identity relationship metadata; leakage protection incomplete.",
                    }
                )
                if not allow_ungrouped:
                    raise ImageError(
                        "Missing source/identity metadata; explicitly allow ungrouped pilot samples to proceed."
                    )
            rows.append(row)
        except (ImageError, OSError, ValueError) as e:
            excluded.append(
                {
                    "sample_id": row.get("sample_id"),
                    "relative_path": row.get("relative_path"),
                    "reason": str(e),
                }
            )
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        parent[find(j)] = find(i)

    related = {}
    exact = defaultdict(list)
    near_pairs = []
    for i, row in enumerate(rows):
        exact[row["pixel_sha256"]].append(i)
        for key in ("source_group", "identity_group"):
            if row.get(key):
                for group in filter(None, row[key].split("|")):
                    token = (key, group.strip())
                    if token in related:
                        union(i, related[token])
                    related[token] = i
        for j in range(i):
            distance = (int(row["phash"], 16) ^ int(rows[j]["phash"], 16)).bit_count()
            if (
                row["sha256"] == rows[j]["sha256"]
                or row["pixel_sha256"] == rows[j]["pixel_sha256"]
                or distance <= near_distance
            ):
                union(i, j)
                near_pairs.append(
                    {
                        "a": rows[j]["sample_id"],
                        "b": row["sample_id"],
                        "distance": distance,
                    }
                )
    drop = set()
    for indexes in exact.values():
        if len(indexes) < 2:
            continue
        conflict = len({rows[i]["label"] for i in indexes}) > 1
        for i in indexes if conflict else indexes[1:]:
            drop.add(i)
            excluded.append(
                {
                    "sample_id": rows[i]["sample_id"],
                    "reason": (
                        "Conflicting exact/pixel duplicate labels"
                        if conflict
                        else "Exact/pixel duplicate excluded"
                    ),
                }
            )
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        if i not in drop:
            groups[find(i)].append(row)
    # Randomized group partitions are scored against per-class target counts.
    # No related group can straddle a partition, including transitive near matches.
    values = sorted(groups.values(), key=lambda g: min(r["sample_id"] for r in g))
    totals = np.array(
        [sum(r["label"] == c for g in values for r in g) for c in CLASSES]
    )
    best = None
    rng = random.Random(seed)
    if all(totals):
        for attempt in range(256):
            order = list(range(len(values)))
            rng.shuffle(order)
            counts = np.zeros((3, 3), dtype=int)
            assigned = {}
            for idx in order:
                gc = np.array(
                    [sum(r["label"] == c for r in values[idx]) for c in CLASSES]
                )
                costs = []
                for s in range(3):
                    future = counts.copy()
                    future[s] += gc
                    costs.append(
                        float(
                            np.square(
                                (future - np.outer(ratios, totals))
                                / np.maximum(totals, 1)
                            ).sum()
                        )
                    )
                chosen = min(range(3), key=lambda s: costs[s])
                assigned[idx] = chosen
                counts[chosen] += gc
            if (counts > 0).all():
                score = float(
                    np.square(counts / totals - np.array(ratios)[:, None]).sum()
                )
                if best is None or score < best[0]:
                    best = (score, assigned)
    out.mkdir(parents=True)
    report = {
        "kind": prov["kind"],
        "input_count": len(raw),
        "included_count": sum(map(len, values)),
        "excluded": excluded,
        "uncertain": uncertain,
        "near_duplicate_pairs": near_pairs,
        "allow_ungrouped": allow_ungrouped,
        "seed": seed,
        "ratios": ratios,
        "near_distance": near_distance,
        "status": "ready" if best else "rejected",
        "warning": "Similarity grouping is approximate; identities and related edits can remain undetected.",
    }
    write_json(out / "quality_report.json", report)
    if best is None:
        raise ImageError(
            f"Cannot form three partitions each containing all classes without related-image leakage. See {out}/quality_report.json"
        )
    accepted = []
    for i, group in enumerate(values):
        group_id = hashlib.sha256(
            "|".join(sorted(r["sample_id"] for r in group)).encode()
        ).hexdigest()
        for row in group:
            row.update(
                split=("train", "validation", "test")[best[1][i]],
                connected_group=group_id,
            )
            accepted.append(row)
    accepted.sort(key=lambda r: r["sample_id"])
    body = {
        "format_version": 1,
        "classes": list(CLASSES),
        "image_root": str(root),
        "preprocessing": policy.to_dict(),
        "provenance": prov,
        "seed": seed,
        "annotations_sha256": sha256(annotations),
        "quality_report_sha256": sha256(out / "quality_report.json"),
        "rows": accepted,
    }
    body["bundle_id"] = hashlib.sha256(canonical(body).encode()).hexdigest()
    write_json(out / "manifest.json", body)
    return {
        "bundle_id": body["bundle_id"],
        "counts": {
            s: dict(Counter(r["label"] for r in accepted if r["split"] == s))
            for s in ("train", "validation", "test")
        },
        "output": str(out),
    }


def load_manifest(path, verify_images=True, image_root=None):
    path = Path(path)
    m = json.loads(path.read_text())
    body = {k: v for k, v in m.items() if k != "bundle_id"}
    if (
        hashlib.sha256(canonical(body).encode()).hexdigest() != m.get("bundle_id")
        or m.get("classes") != list(CLASSES)
        or m.get("format_version") != 1
    ):
        raise ImageError("Manifest integrity or class mapping is invalid.")
    if sha256(path.parent / "quality_report.json") != m["quality_report_sha256"]:
        raise ImageError("Dataset quality report changed.")
    Preprocessing(**m["preprocessing"]).validate()
    root = Path(m["image_root"] if image_root is None else image_root).resolve()
    seen = {}
    ids = set()
    for row in m["rows"]:
        if (
            row["sample_id"] in ids
            or row["label"] not in CLASSES
            or row["split"] not in ("train", "validation", "test")
        ):
            raise ImageError("Invalid manifest sample or label.")
        ids.add(row["sample_id"])
        if (
            row["connected_group"] in seen
            and seen[row["connected_group"]] != row["split"]
        ):
            raise ImageError("Related group leaks across dataset partitions.")
        seen[row["connected_group"]] = row["split"]
        p = (root / row["relative_path"]).resolve()
        if (
            not p.is_relative_to(root)
            or not p.is_file()
            or (verify_images and sha256(p) != row["sha256"])
        ):
            raise ImageError(
                f'Missing, escaped or changed image: {row["relative_path"]}'
            )
    for s in ("train", "validation", "test"):
        if {r["label"] for r in m["rows"] if r["split"] == s} != set(CLASSES):
            raise ImageError(f"Partition {s} must contain all three classes.")
    return m if image_root is None else {**m, "image_root": str(root)}


class ImageDataset:
    def __init__(self, manifest, split):
        self.manifest = manifest
        self.rows = [r for r in manifest["rows"] if r["split"] == split]
        self.policy = Preprocessing(**manifest["preprocessing"])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        from .preprocessing import preprocess

        row = self.rows[i]
        path = Path(self.manifest["image_root"]) / row["relative_path"]
        if sha256(path) != row["sha256"]:
            raise ImageError("Image changed after dataset validation.")
        tensor, _, _ = preprocess(path, self.policy)
        return tensor, CLASSES.index(row["label"]), row["sample_id"]
