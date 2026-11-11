import pytest
import torch

from pytorch_ood.api import DeviceMismatchError
from pytorch_ood.detector import MCM
from tests.helpers import requires


@requires(cuda=1)
def test_text_embeddings_define_the_device(accelerator):
    detector = MCM(None, torch.randn(3, 8, device=accelerator))

    assert detector.device == accelerator
    assert detector.predict_features(torch.randn(5, 8, device=accelerator)).device == accelerator
    with pytest.raises(DeviceMismatchError):
        detector.predict_features(torch.randn(5, 8))
    assert detector.text_embeddings.device == accelerator  # predicting moved nothing
