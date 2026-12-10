"""Lightweight tests for Dense-Swish-CNN + Bi-LSTM, Meso4, Grad-CAM and architecture-aware training."""

import json
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from deeptrace.models import build_model
from deeptrace.models.hybrid import DenseSwishBiLSTM
from deeptrace.models.mesonet import Meso4
from deeptrace.explain import grad_cam, explain_prepared
from deeptrace.metrics import binary_metrics


def batch(B=2, T=4, size=32):
    torch.manual_seed(0)
    frames = torch.rand(B, T, 3, size, size)
    mask = torch.ones(B, T, dtype=torch.bool)
    if B > 1:
        mask[1, 2:] = False
    frames[~mask] = 0
    return frames, mask


def test_shapes_and_unknown_architecture():
    frames, mask = batch()
    assert build_model("dense_swish_bilstm_v1").eval()(frames, mask).shape == (2,)
    assert build_model("meso4").eval()(frames, mask).shape == (2,)
    assert build_model("frame_cnn_v1").eval()(frames, mask).shape == (2,)
    with pytest.raises(ValueError):
        build_model("unknown_model_arch")


def test_padding_is_excluded():
    frames, mask = batch()
    model = DenseSwishBiLSTM().eval()
    with torch.no_grad():
        a = model(frames, mask)
        frames2 = frames.clone()
        frames2[~mask] = 0.9  # change only padded content
        b = model(frames2, mask)
    assert torch.allclose(a, b, atol=1e-6)


def test_meso4_padding_and_forward():
    frames, mask = batch(2, 4, 256)
    model = Meso4().eval()
    with torch.no_grad():
        out = model(frames, mask)
    assert out.shape == (2,)
    assert torch.isfinite(out).all()


def test_noncontiguous_mask_and_all_invalid_rejected():
    frames, mask = batch(1, 4)
    mask[0] = torch.tensor([True, False, True, True])
    model = DenseSwishBiLSTM().eval()
    assert torch.isfinite(model(frames, mask)).all()
    with pytest.raises(ValueError):
        model(frames, torch.zeros_like(mask))


def test_gradients_reach_encoder_and_lstm():
    frames, mask = batch()
    model = DenseSwishBiLSTM().train()
    model(frames, mask).sum().backward()
    for part in (model.encoder.stem, model.lstm, model.head):
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0 for p in part.parameters()
        )


def test_gradcam_and_explain_prepared(tmp_path):
    frames, mask = batch(1, 4)
    model = DenseSwishBiLSTM().eval()
    cams, logit, importance = grad_cam(model, frames, mask)
    assert (
        cams.shape == (4, 32, 32)
        and 0 <= cams.min()
        and cams.max() <= 1
        and importance.shape == (4,)
    )
    np.savez(
        tmp_path / "s.npz",
        frames=frames[0].numpy(),
        mask=mask[0].numpy(),
        frame_indices=np.arange(4),
    )
    meta = explain_prepared(model, tmp_path / "s.npz", tmp_path / "out")
    assert (tmp_path / "out" / meta["frames"][0]["image"]).is_file()
    assert (
        json.loads((tmp_path / "out/explanation.json").read_text())["method"]
        == "Grad-CAM"
    )


def test_metrics_basic():
    m = binary_metrics([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9], 0.5)
    assert (
        m["accuracy"] == 0.5
        and m["roc_auc"] == 0.75
        and m["precision"] == 0.5
        and m["recall"] == 0.5
    )


@pytest.mark.parametrize("arch", ["frame_cnn_v1", "dense_swish_bilstm_v1"])
def test_software_check_roundtrip(tmp_path, arch):
    cv2 = pytest.importorskip("cv2")
    from deeptrace.software_check import run_software_check

    result = run_software_check(tmp_path / "check", arch)
    assert (
        result["status"] == "software_check_complete"
        and result["kind"] == "synthetic_software_test"
    )
    ck = torch.load(result["checkpoint"], map_location="cpu", weights_only=True)
    assert ck["architecture"] == arch


def test_video_resume_matches_uninterrupted_training(tmp_path):
    from deeptrace.data.manifest import prepare_dataset
    from deeptrace.data.sample import create_sample
    from deeptrace.training import train_baseline

    sample = tmp_path / "sample"
    create_sample(sample)
    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps({"preprocessing": {"frame_count": 4, "image_size": 64}})
    )
    bundle = tmp_path / "bundle"
    result = prepare_dataset(
        sample / "annotations.csv", sample, sample / "provenance.json", bundle, settings
    )
    assert result["status"] == "ready", result
    config = tmp_path / "train.json"
    config.write_text(json.dumps({"epochs": 1, "batch_size": 2}))
    first = tmp_path / "first"
    train_baseline(bundle, first, config, software_test=True)
    config.write_text(json.dumps({"epochs": 2, "batch_size": 2}))
    for name, resume in (
        ("resumed", first / "checkpoints/last.pt"),
        ("continuous", None),
    ):
        train_baseline(
            bundle, tmp_path / name, config, software_test=True, resume=resume
        )
    last = [
        torch.load(tmp_path / name / "checkpoints/last.pt", weights_only=True)
        for name in ("resumed", "continuous")
    ]
    assert last[0]["history"] == last[1]["history"]
    for key, value in last[0]["state_dict"].items():
        torch.testing.assert_close(value, last[1]["state_dict"][key], rtol=0, atol=0)
