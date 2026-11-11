import pytest
import torch

from pytorch_ood.api import DeviceMismatchError
from pytorch_ood.detector import DICE
from tests.helpers import requires


@requires(cuda=1)
def test_state_is_on_the_device_of_the_weights(accelerator):
    w = torch.randn(3, 8, device=accelerator)
    b = torch.randn(3, device=accelerator)
    detector = DICE(None, w, b, p=0.5)
    assert detector.device == accelerator

    detector.fit_features(
        torch.randn(40, 8, device=accelerator), torch.zeros(40, device=accelerator).long()
    )

    assert detector.masked_w.device == accelerator
    assert detector.mean_activation.device == accelerator
    assert detector.device == accelerator
    with pytest.raises(DeviceMismatchError):
        detector.predict_features(torch.randn(5, 8))


def test_the_weights_stay_where_they_are(seed: torch.Generator):
    w = torch.randn(3, 8, generator=seed)
    assert DICE(None, w, torch.zeros(3), p=0.5).weight.device == w.device
