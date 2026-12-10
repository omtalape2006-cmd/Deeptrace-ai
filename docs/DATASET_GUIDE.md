# Dataset acquisition, annotations and integrity

No legitimate labeled research dataset was found locally on 2026-10-09. Candidate names in the master plan are not acquisition evidence. The software pipeline is implemented; research-data acceptance remains blocked.

## Candidate access and recommendation

| Candidate | Official access and restrictions | Initial role |
|---|---|---|
| FaceForensics++ | Apply using the maintainers' form; download script is supplied after acceptance. Data terms limit use to noncommercial research/education; the code's MIT license is separate. | Recommended initial small RGB-video subset after approval; clear manipulated/source relationships help grouping. |
| Celeb-DF | Request access through the maintainers' form and accept their data terms; published test list exists. | Compatible future external evaluation or alternative if already authorized. |
| DFDC | Start from Meta's official dataset page and its linked access route; check applicable access/license terms before acquiring any subset. | Larger candidate; no automatic download or assumption of access. |
| UADFV | No current official acquisition/license route was verified during this audit. Obtain it through the original maintainers with annotations and usage permission. | Conditional smaller alternative, not supplied locally. |
| ForgeryNIR | Official repository describes near-infrared source images and generated image datasets; review its source-data terms before access/use. | Excluded from initial RGB-video baseline; do not substitute the distinct DeepfakeNIR dataset silently. |

Sources checked 2026-10-09: [FaceForensics++ maintainer instructions](https://github.com/ondyari/FaceForensics), [FaceForensics data terms](https://kaldir.vc.in.tum.de/faceforensics_tos.pdf), [Celeb-DF maintainers](https://github.com/yuezunli/celeb-deepfakeforensics), [Meta DFDC page](https://ai.meta.com/datasets/dfdc/), [ForgeryNIR maintainers](https://github.com/AEP-WYK/forgerynir). Access and terms can change; retain the terms/version supplied with your approved data. No access forms were submitted and no research videos were downloaded by this implementation.

## Procedure for a legitimate small sample

1. Request FaceForensics++ access through the official route, or use an already authorized candidate dataset. Retain the approval and usage terms privately.
2. Obtain a deliberately limited set of original and corresponding manipulated videos plus official annotation/source metadata. Include enough independent connected source/identity groups to create three nonempty partitions and both classes in training. More than the mathematical minimum of three groups is advisable; do not claim a small sample validates generalization.
3. Export verified records to the CSV below. Map an official annotation to real=0/fake=1. Do not infer truth from arbitrary filenames. For manipulation involving multiple source/donor videos, list all known source IDs separated by `|`; list all known identity memberships similarly.
4. Keep every derivative/compression/identity-related sample in the same connected group. Decide whether to preserve official partitions or use this custom grouping. The implemented splitter produces a **custom** deterministic grouped split, not an official benchmark split. Preserve official holdouts separately for any later official-protocol claim.
5. Fill provenance only after checking annotations and terms, then run dataset preparation. Inspect the quality report, exclusions, class distribution, actual crop galleries and split lists. Fix rejected rows and use a fresh output path.
6. Once the bundle is accepted and crop quality is inspected, run smoke training, then choose the validation protocol before full research experiments.

## Annotation schema

Required header:

```csv
video_id,relative_path,dataset,label,label_source,source_group_id,identity_group_id
```

All records require a unique safe ID (`A-Z`, `a-z`, digits, `_`, `-`), video path relative to the selected media root, explicit binary annotation, dataset identifier and traceable `label_source` such as an official metadata record. Group columns must exist; unknown values are empty, never guessed. At least one known group is required unless `--allow-ungrouped` is explicitly supplied. That override weakens leakage guarantees and is recorded in configuration. Dataset-scoped group IDs are compared within the same group category. Coordinate shared identities across datasets before a combined experiment; current automatic identity matching does not span different dataset namespaces.

Keep media under a directory you choose, with `annotations.csv` and `provenance.json`. A research provenance record has:

```json
{
  "kind": "research",
  "dataset_version": "REPLACE_WITH_OFFICIAL_RELEASE_OR_SUBSET_VERSION",
  "annotation_source": "REPLACE_WITH_OFFICIAL_ANNOTATION_REFERENCE",
  "usage_terms": "REPLACE_WITH_ACCEPTED_TERMS_REFERENCE",
  "labels_verified": true
}
```

This is a **template**, not proof of verified data. `labels_verified` is the preparer's attestation; code cannot certify annotation truth or legal permission. No prefilled research labels are supplied.

```bash
.venv-review/bin/python scripts/deeptrace dataset \
  --annotations data/approved-sample/annotations.csv \
  --video-root data/approved-sample \
  --provenance data/approved-sample/provenance.json \
  --config configs/dataset-research.json \
  --output outputs/approved-dataset
```

`dataset-research.json` proposes 16 frames, 224 × 224, face mode and at least four valid face frames. This is a proposed adaptation policy, not a verified paper setting. Use a documented full-frame configuration if justified; inspect detector failures rather than silently falling back.

## Runnable synthetic workflow

```bash
.venv-review/bin/python scripts/deeptrace sample --output outputs/fixture-media
.venv-review/bin/python scripts/deeptrace dataset --annotations outputs/fixture-media/annotations.csv --video-root outputs/fixture-media --provenance outputs/fixture-media/provenance.json --config configs/dataset-smoke.json --output outputs/fixture-dataset
```

The sample generator creates geometric animations with explicit control/edit targets. It does **not** generate human deepfakes or assign legitimate real/fake labels. Provenance is `synthetic_software_test`; mapping is `fixture_control=0`, `fixture_modified=1`. Synthetic checkpoints are refused by normal research training/evaluation/prediction commands.

## Integrity behavior and outputs

Preparation validates IDs, labels/provenance, root-contained paths, readability, byte duplicates, resource limits and complete decoding through the final sampled frame. Matching-label exact duplicates are excluded; conflicting duplicate labels and invalid/missing input reject the bundle. Connected components include source memberships, identity memberships and exact-byte duplicates, including duplicate annotation bridges. Groups are seeded and allocated to train/validation/test with at least one group each. Ratios target group counts, not exact video counts; the splitter is not class-stratified. Class imbalance and single-class partitions are reported; training requires both training classes.

Splits are assigned before frame extraction. Any preparation failure produces a rejected quality report and no consumable bundle/splits. Exclusions are explicit rather than silently scored as real.

Outputs: `manifest.csv`, `quality_report.json`, `quality_report.md`, `provenance.json`, `config.json`, `splits/{train,validation,test}.csv`, per-video `prepared/` artifacts and `bundle.json`. Bundle IDs hash immutable CSV/config/provenance artifacts. Prepared NPZ bytes and stable provenance are validated at tensor load; elapsed time is excluded from the provenance digest so repeated preparation remains reproducible. Observational timing remains in the original per-video manifest.

Known limitations: no near-duplicate/perceptual matcher, no identity recognition, unknown identities remain unverified, custom splits do not reproduce official protocols automatically, and Haar crop quality has not been benchmarked on legitimate data. A passed audit guarantees separation of the **known annotations**, not all possible related people/media.
