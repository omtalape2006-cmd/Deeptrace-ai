"""Connected source/identity/duplicate groups, never frame-level random splits."""

import random
from collections import Counter
from ..pipeline import PipelineError

SPLITS = ("train", "validation", "test")


def connected_groups(rows):
    parents = list(range(len(rows)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    owners = {}
    for i, row in enumerate(rows):
        tokens = []
        for field in ("source_group_id", "identity_group_id"):
            tokens.extend(
                (row["dataset"], field, token.strip())
                for token in row.get(field, "").split("|")
                if token.strip()
            )
        if row.get("sha256"):
            tokens.append(("global", "checksum", row["sha256"]))
        if row.get("connected_group_id"):
            tokens.append(("global", "connected_component", row["connected_group_id"]))
        for token in tokens:
            if token in owners:
                parents[find(i)] = find(owners[token])
            owners[token] = i
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(find(i), []).append(row["video_id"])
    return sorted(
        (sorted(group) for group in groups.values()), key=lambda group: group[0]
    )


def assign_splits(rows, ratios=(0.6, 0.2, 0.2), seed=42):
    if (
        len(ratios) != 3
        or any(type(r) not in (int, float) or not 0 < r < 1 for r in ratios)
        or abs(sum(ratios) - 1) > 1e-8
    ):
        raise PipelineError(
            "invalid_split", "Three positive split ratios must sum to one"
        )
    groups = connected_groups(rows)
    if len(groups) < 3:
        raise PipelineError(
            "insufficient_groups",
            "At least three independent connected groups are required",
        )
    random.Random(seed).shuffle(groups)
    # Allocate group counts with at least one group in each partition.
    counts = [1, 1, 1]
    for _ in range(len(groups) - 3):
        choice = max(range(3), key=lambda i: ratios[i] * len(groups) - counts[i])
        counts[choice] += 1
    mapping = {}
    cursor = 0
    for split, count in zip(SPLITS, counts):
        for group in groups[cursor : cursor + count]:
            group_id = min(group)
            for video_id in group:
                mapping[video_id] = (split, group_id)
        cursor += count
    return mapping


def audit_splits(rows):
    violations = []
    for group in connected_groups(rows):
        memberships = {row["split"] for row in rows if row["video_id"] in group}
        if len(memberships) != 1:
            violations.append({"group": group, "splits": sorted(memberships)})
    if len({row["video_id"] for row in rows}) != len(rows):
        violations.append({"reason": "duplicate_video_id"})
    return {
        "passed": not violations,
        "violations": violations,
        "connected_group_count": len(connected_groups(rows)),
        "class_distribution": {
            split: dict(
                Counter(str(row["label"]) for row in rows if row["split"] == split)
            )
            for split in SPLITS
        },
        "unknown_source_groups": sum(not row.get("source_group_id") for row in rows),
        "unknown_identity_groups": sum(
            not row.get("identity_group_id") for row in rows
        ),
        "guarantee": "Known annotation groups and exact-byte duplicates only; unannotated identities and near duplicates are not verified",
    }
