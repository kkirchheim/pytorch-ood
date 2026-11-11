"""
Value tests for :class:`TemperatureScaling`; the detector contract covers its API.
"""

from typing import Tuple

import pytest
import torch
from torch import Tensor

from pytorch_ood.api import DeviceMismatchError
from pytorch_ood.detector import TemperatureScaling
from tests.helpers import requires


def _calibrated_after_dividing_by(t: float, n: int = 4000, c: int = 5) -> Tuple[Tensor, Tensor]:
    """Logits ``t * z`` with labels drawn from ``softmax(z)``: dividing by ``t`` calibrates them."""
    generator = torch.Generator().manual_seed(0)
    z = 3 * torch.randn(n, c, generator=generator)
    y = torch.multinomial(z.softmax(dim=1), 1, generator=generator).squeeze(1)
    return t * z, y


@pytest.mark.parametrize("t", [0.5, 4.0])
def test_fit_recovers_the_calibrating_temperature(t: float):
    logits, y = _calibrated_after_dividing_by(t)

    detector = TemperatureScaling(None).fit_logits(logits, y)

    assert detector.t.item() == pytest.approx(t, rel=0.05)


def test_temperature_is_a_float_until_fit():
    detector = TemperatureScaling(None)
    assert detector.t == 1.0 and not isinstance(detector.t, torch.nn.Parameter)
    assert detector.device is None


@requires(cuda=1)
def test_fitted_temperature_is_on_the_device_of_the_logits(accelerator):
    logits, labels = _calibrated_after_dividing_by(2.0, n=200)
    detector = TemperatureScaling(None).fit_logits(logits.to(accelerator), labels.to(accelerator))

    assert detector.t.device == accelerator
    assert detector.device == accelerator
    with pytest.raises(DeviceMismatchError):
        detector.predict_logits(logits)
