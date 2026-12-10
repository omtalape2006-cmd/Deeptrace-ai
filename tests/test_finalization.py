import json

import pytest
import torch

from deeptrace.image.preprocessing import CLASSES
from deeptrace.image.training import TrainConfig as ImageTrainConfig, metrics
from deeptrace.models.baseline import FrameCNN
from deeptrace.training import TrainConfig as VideoTrainConfig


def test_resource_budget_validation(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"workers": -1}))
    for cls in (ImageTrainConfig, VideoTrainConfig):
        with pytest.raises(ValueError, match="workers"):
            cls.load(config)
    config.write_text(
        json.dumps({"cache_features": True, "fine_tune_last_block": True})
    )
    with pytest.raises(ValueError, match="fine-tuning"):
        ImageTrainConfig.load(config)
    with pytest.raises(ValueError, match="group-aware"):
        VideoTrainConfig(max_train_samples=2).check_sample_count(3)


def test_frame_scores_and_aggregation_ignore_padding():
    model = FrameCNN().eval()
    frames = torch.rand(2, 3, 3, 16, 16)
    mask = torch.tensor([[True, False, True], [False, True, False]])
    with torch.inference_mode():
        logits = model.frame_logits(frames, mask)
        expected = torch.stack((logits[:2].mean(), logits[2]))
        torch.testing.assert_close(model(frames, mask), expected)
        frames[~mask] = 1234
        torch.testing.assert_close(model(frames, mask), expected)


def test_image_metric_mapping_and_error_rates():
    result = metrics([0, 1, 2], [[0.9, 0.05, 0.05], [0.6, 0.3, 0.1], [0.1, 0.1, 0.8]])
    assert result["confusion_order"] == list(CLASSES)
    assert result["per_class"]["REAL"]["false_positive_rate"] == 0.5
    assert result["per_class"]["AI_GENERATED"]["false_negative_rate"] == 1
    assert result["per_class"]["MANIPULATED"]["roc_auc"] == 1


def test_threshold_selection_keeps_recall_and_specificity():
    from deeptrace.metrics import select_binary_threshold

    result = select_binary_threshold([0, 0, 1, 1], [0.10, 0.20, 0.30, 0.40])
    assert 0.20 < result["threshold"] <= 0.30
    assert result["recall"] == result["balanced_accuracy"] == 1.0


def test_texture_detector_masks_padding_and_supports_cam():
    from deeptrace.explain import grad_cam
    from deeptrace.models import build_model

    model = build_model("texture_cnn_v1").eval()
    frames = torch.rand(1, 3, 3, 32, 32)
    mask = torch.tensor([[True, False, True]])
    baseline = model(frames, mask)
    frames[:, 1] = 0
    torch.testing.assert_close(model(frames, mask), baseline)
    heatmaps, _, _ = grad_cam(model, frames, mask)
    assert heatmaps.shape == (2, 32, 32)


def test_transfer_detector_matches_cached_features_and_supports_cam():
    from deeptrace.explain import grad_cam
    from deeptrace.models import build_model

    model = build_model("transfer_video_cnn_v1").eval()
    frames = torch.rand(1, 3, 3, 64, 64)
    mask = torch.tensor([[True, False, True]])
    with torch.no_grad():
        cached = model.encode_batch(frames, mask)
        torch.testing.assert_close(model(frames, mask), model(cached, mask))
    maps, _, _ = grad_cam(model, frames, mask)
    assert maps.shape == (2, 64, 64)
