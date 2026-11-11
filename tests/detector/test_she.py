import pytest
import torch

from pytorch_ood.api import DeviceMismatchError
from pytorch_ood.detector import SHE
from tests.helpers import requires


def test_negated_inner_product_with_pattern_of_predicted_class():
    # the head is the identity, so the predicted class is the argmax of the features
    detector = SHE(encoder=None, head=torch.nn.Identity())
    detector.patterns = torch.tensor([[1.0, 0.0], [0.0, 3.0]])
    z = torch.tensor([[2.0, 1.0], [0.0, 2.0]])
    # predicted classes 0 and 1; inner products 2 and 6
    torch.testing.assert_close(detector.predict_features(z), torch.tensor([-2.0, -6.0]))


@requires(cuda=1)
def test_fit_and_predict_stay_on_the_device_of_the_head(accelerator):
    head = torch.nn.Linear(4, 3).to(accelerator)
    z = torch.randn(60, 4, device=accelerator)
    y = head(z).argmax(dim=1)  # all predictions are correct
    detector = SHE(encoder=None, head=head)

    with pytest.raises(DeviceMismatchError):
        detector.fit_features(z.cpu(), y.cpu())

    detector.fit_features(z, y)
    assert detector.patterns.device == accelerator
    with pytest.raises(DeviceMismatchError):
        detector.predict_features(z.cpu())
    state = detector.patterns
    assert detector.predict_features(z).device == accelerator
    assert detector.patterns is state
    assert next(head.parameters()).device == accelerator
