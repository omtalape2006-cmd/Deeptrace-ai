"""Bounded SID-Set publisher preview acquisition; never downloads the full archive."""

import csv
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen

from .data import sha256, write_json
from .preprocessing import CLASSES, ImageError, load_image

SOURCE = "https://huggingface.co/datasets/saberzl/SID_Set"


def fetch_bytes(url, limit=20 * 1024 * 1024):
    for attempt in range(3):
        try:
            request = Request(
                url, headers={"User-Agent": "DeepTrace-College-Research/0.1"}
            )
            with urlopen(request, timeout=40) as response:
                if urlparse(response.url).scheme != "https":
                    raise ImageError("Dataset response redirected away from HTTPS.")
                raw = response.read(limit + 1)
                if len(raw) > limit:
                    raise ImageError("Remote resource exceeds download limit.")
                return raw
        except OSError:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def fetch_sid(output, per_class=30, max_rows=600):
    out = Path(output)
    if out.exists():
        raise ImageError("Download directory exists; select a new destination.")
    if not 3 <= per_class <= 200 or not 10 <= max_rows <= 2000:
        raise ImageError("CPU pilot limits: 3–200 images/class; 10–2000 scanned rows.")
    card = fetch_bytes(SOURCE + "/raw/main/README.md").decode()
    if "license: cc-by-4.0" not in card:
        raise ImageError(
            "Publisher license metadata changed; review before acquisition."
        )
    out.mkdir(parents=True)
    (out / "images").mkdir()
    (out / "publisher-dataset-card.md").write_text(card)
    counts = [0, 0, 0]
    records = []
    failures = []
    revisions = set()

    def download(entry):
        row = entry["row"]
        label = row["label"]
        sample_id = row["img_id"]
        if (
            type(label) is not int
            or label not in range(3)
            or not re.fullmatch(r"[A-Za-z0-9_-]+", sample_id)
        ):
            return None, {
                "row": entry["row_idx"],
                "reason": "Invalid publisher ID or label",
            }
        src = row["image"]["src"]
        parsed = urlparse(src)
        if (
            parsed.scheme != "https"
            or parsed.hostname != "datasets-server.huggingface.co"
        ):
            return None, {"row": entry["row_idx"], "reason": "Unexpected image host"}
        path = out / "images" / (sample_id + ".jpg")
        try:
            raw = fetch_bytes(src)
            load_image(raw)
            path.write_bytes(raw)
            revision = parsed.path.split("/--/")[1]
            return {
                "sample_id": sample_id,
                "relative_path": str(path.relative_to(out)),
                "label": CLASSES[label],
                "label_source": SOURCE + "#label",
                "source_group": "",
                "identity_group": "",
                "official_split": "train",
                "upstream_row": entry["row_idx"],
                "upstream_revision": revision,
                "preview_asset": parsed.scheme + "://" + parsed.netloc + parsed.path,
                "sha256_download": sha256(path),
            }, None
        except (OSError, ValueError, KeyError, IndexError) as error:
            return None, {"row": entry["row_idx"], "reason": str(error)}

    with ThreadPoolExecutor(max_workers=3) as pool:
        for offset in range(0, max_rows, 100):
            query = urlencode(
                {
                    "dataset": "saberzl/SID_Set",
                    "config": "default",
                    "split": "train",
                    "offset": offset,
                    "length": min(100, max_rows - offset),
                }
            )
            page = json.loads(
                fetch_bytes("https://datasets-server.huggingface.co/rows?" + query)
            )
            selected = []
            pending = counts.copy()
            for entry in page["rows"]:
                label = entry["row"]["label"]
                if (
                    type(label) is int
                    and label in range(3)
                    and pending[label] < per_class
                ):
                    selected.append(entry)
                    pending[label] += 1
            for record, failure in pool.map(download, selected):
                if failure:
                    failures.append(failure)
                else:
                    records.append(record)
                    counts[CLASSES.index(record["label"])] += 1
                    revisions.add(record["upstream_revision"])
            print(f"SID preview: {dict(zip(CLASSES,counts))}", flush=True)
            if min(counts) >= per_class:
                break
    fields = [
        "sample_id",
        "relative_path",
        "label",
        "label_source",
        "source_group",
        "identity_group",
        "official_split",
        "upstream_row",
        "upstream_revision",
        "preview_asset",
        "sha256_download",
    ]
    with (out / "annotations.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    prov = {
        "kind": "research",
        "dataset": "SID-Set publisher preview subset",
        "source_url": SOURCE,
        "license": "CC-BY-4.0 (publisher declaration; preserve underlying creator attributions)",
        "labels_verified": True,
        "annotation_policy": "Publisher numeric labels: 0 REAL, 1 fully synthetic, 2 tampered. No filename-derived labels.",
        "representation": "Dataset viewer JPEG derivatives, not full original parquet images; no transformations applied locally.",
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "upstream_revisions": sorted(revisions),
        "attribution": "Huang et al., SIDA, CVPR 2025; underlying OpenImages/COCO/Flickr creators per publisher card.",
        "limitations": [
            "Small sequential train-only preview sample; not representative.",
            "Source identity and original/tampered relationships not provided by preview metadata.",
            "Official validation/test sets not downloaded; local pilot holdout is not the official test set.",
        ],
    }
    write_json(out / "provenance.json", prov)
    result = {
        "counts": dict(zip(CLASSES, counts)),
        "failures": failures,
        "output": str(out),
        "status": (
            "ready"
            if min(counts) >= per_class and len(revisions) == 1
            else "incomplete"
        ),
    }
    write_json(out / "acquisition.json", result)
    if result["status"] != "ready":
        raise ImageError(
            "Incomplete or mixed-revision download. See acquisition.json; do not claim a complete subset."
        )
    return result
