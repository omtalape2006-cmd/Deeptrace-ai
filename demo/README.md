# Review demonstration

Run `bash scripts/launch-prototype.sh` from the repository root, open `http://127.0.0.1:8501`, and choose **Video Forensics**. Select **Frame CNN · frame-42** and upload the primary REAL clip. Click **Analyze video**, then repeat with the primary FAKE clip. Open **Analysis Reports** to export JSON or HTML.

| Role | Publisher label | Exact local file |
|---|---|---|
| Primary | REAL | [real_v5.avi](videos/real_v5.avi) |
| Primary | FAKE | [fake_vs36.avi](videos/fake_vs36.avi) |
| Backup | REAL | [real_v3.avi](videos/real_v3.avi) |
| Backup | FAKE | [fake_vs2.avi](videos/fake_vs2.avi) |

Keep the original bytes because re-encoding can shift the scores. The manifest records each clip SHA-256, recorded result, threshold, and the review checkpoint identity.

The clips are lossless reconstructions of eight prepared frames per SDFVD2 holdout example. Their labels come from the publisher annotations. These examples were selected to demonstrate the workflow. On the full pilot holdout the checkpoint detected 3 of 11 fake videos and falsely flagged 6 of 10 real videos. Grad-CAM shows regions that influenced the model's output.

The videos are local dataset derivatives kept outside Git. Keep this directory with a local demo copy of the repository and consult the dataset's usage terms before sharing the media.
