# Datasets and models

| Dataset | Local contents and use | Provenance and limits |
|---|---|---|
| SID-Set preview | 90 publisher viewer JPEGs. 54 train, 18 validation, 18 test. Each split has equal counts of real, fully synthetic, and tampered images. The 224-pixel input uses a center crop after resizing the short side to 256, with ImageNet normalization. | Publisher labels and revision are in `data/image/sid-pilot-manifest/manifest.json`. The record reports CC BY 4.0 and underlying creator attribution obligations. Source and identity relationships are missing. The local holdout comes from the upstream training preview. [Recorded source](https://huggingface.co/datasets/saberzl/SID_Set) |
| SDFVD2 pilot | 106 prepared videos. Train 27 real and 37 fake, validation 16 real and 5 fake, test 10 real and 11 fake. The finalization runs use full-frame 128-pixel letterboxing and eight requested frames per video. | Source labels come from publisher real/fake folders. Local provenance records CC BY 4.0 with attribution. Known source groups were used, but the manifest lacks verified identity groups. Near-duplicate content across sources has not been independently ruled out. [Recorded source](https://data.mendeley.com/datasets/zzb7jyy8w8/1) |
| Meso4 local manifest | Metadata and splits are present. Six prepared sequences referenced by the manifest are missing. | Training provenance and detection performance could not be established from the checkout. |
| Synthetic fixtures | Generated image and video samples exercise preprocessing, training, evaluation and checkpoint loading. | Software verification only. |

The image quality report accepted all 90 previews, flagged missing relationship metadata for all 90, and found zero near-duplicate pairs at its configured perceptual distance of six. The frozen video quality report recorded 106 prepared clips, zero exact duplicate exclusions and zero reported input issues. Those checks do not establish label accuracy or identity independence.

The license entries above reflect local provenance records. Verify the publisher terms and underlying attribution before redistributing media.

| Model | Parameters | Status |
|---|---:|---|
| EfficientNet-B0 | 4,011,391 | Torchvision ImageNet weights. The selected pilot trained its 3,843-parameter three-class head. Selective final-block fine-tuning was evaluated on validation. |
| FrameCNN | 6,065 | Locally trained on binary SDFVD2 labels. Selected for the smallest checkpoint, fastest video pilot and lower validation log loss among the paired runs. |
| Dense-Swish CNN + Bi-LSTM | 33,073 | Locally trained binary video model, including a paired run on the same prepared letterbox data. Had higher validation ROC-AUC and higher log loss than FrameCNN in that comparison. |
| Meso4 | 27,898 | Local binary video checkpoint executes using detectable face crops. Its training provenance and accuracy are unverified. |

FaceForensics++, DFDC and Celeb-DF are research candidates listed in the preliminary report. Start a future acquisition by confirming access terms and publishing citations in the provenance file. Limit the first download to a curated identity-grouped subset and probe decode quality before retrieving more. Keep its official test partition separate and retain source files in one place. Three-class video modeling needs verified fully generated video labels and manipulated-video labels before extending the existing video head. Both selected checkpoints and their results are in the [evaluation report](EVALUATION.md).
