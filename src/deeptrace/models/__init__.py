"""DeepTrace model definitions and architecture registry."""

from .baseline import FrameCNN
from .hybrid import DenseSwishBiLSTM
from .mesonet import Meso4
from .texture import TextureCNN
from .transfer_video import TransferVideoCNN

ARCHITECTURES = {
    "frame_cnn_v1": FrameCNN,
    "dense_swish_bilstm_v1": DenseSwishBiLSTM,
    "meso4": Meso4,
    "texture_cnn_v1": TextureCNN,
    "transfer_video_cnn_v1": TransferVideoCNN,
}


def build_model(architecture: str):
    """Instantiate a registered DeepTrace detection model."""
    try:
        return ARCHITECTURES[architecture]()
    except KeyError:
        raise ValueError(
            f"Unknown architecture {architecture!r}; choose from {sorted(ARCHITECTURES)}"
        ) from None
