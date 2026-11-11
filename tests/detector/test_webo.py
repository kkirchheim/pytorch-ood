import math

import pytest
import torch

from pytorch_ood.api import DeviceMismatchError
from pytorch_ood.detector import WeightedEBO
from tests.helpers import requires


@pytest.mark.parametrize(
    "logits, weights, expected",
    [
        pytest.param([0.0, math.log(3.0)], [2.0, 1.0], -math.log(5.0), id="weighted-sum"),
        # exp(100) overflows float32
        pytest.param([100.0, 0.0], [1.0, 1.0], -100.0, id="large-logit"),
        pytest.param([100.0, 0.0], [0.0, 1.0], 0.0, id="zero-weight-removes-the-class"),
        pytest.param([100.0, 0.0], [-1.0, 1.0], 0.0, id="negative-weight-is-clipped"),
    ],
)
def test_matches_closed_form(logits, weights, expected):
    scores = WeightedEBO(None, torch.tensor(weights)).predict_logits(torch.tensor([logits]))
    torch.testing.assert_close(scores, torch.tensor([expected]))


@requires(cuda=1)
def test_weights_define_the_device(accelerator):
    detector = WeightedEBO(None, torch.ones(3, device=accelerator))

    assert detector.device == accelerator
    assert detector.predict_logits(torch.zeros(2, 3, device=accelerator)).device == accelerator
    with pytest.raises(DeviceMismatchError):
        detector.predict_logits(torch.zeros(2, 3))
    assert detector.weights.device == accelerator  # predicting moved nothing
