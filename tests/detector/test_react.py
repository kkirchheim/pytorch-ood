import numpy as np
import pytest
import torch

from pytorch_ood.detector import ReAct
from pytorch_ood.model import WideResNet
from tests.helpers import requires


def test_explicit_threshold_needs_no_fit():
    """Passing an explicit threshold allows scoring without fitting."""
    model = WideResNet(num_classes=10).eval()
    detector = ReAct(
        backbone=model.feature_maps,
        head=model.forward_feature_maps,
        threshold=1.0,
    )
    output = detector(torch.randn(size=(8, 3, 32, 32)))
    assert output.shape == (8,)


def test_threshold_matches_percentile():
    """fit_feature_maps sets the threshold to the requested activation percentile."""
    feature_maps = torch.arange(0, 100, dtype=torch.float32).reshape(10, 10)
    y = torch.zeros(10, dtype=torch.long)

    detector = ReAct(backbone=None, head=lambda x: x, percentile=0.9)
    detector.fit_feature_maps(feature_maps, y)

    expected = float(np.percentile(feature_maps.numpy(), 90))
    assert detector.threshold == pytest.approx(expected, abs=5e-5)


@requires(cuda=1)
def test_fit_loader_with_model_on_accelerator(accelerator):
    backbone = torch.nn.Conv2d(3, 4, kernel_size=3, padding=1).to(accelerator)
    head = torch.nn.Sequential(
        torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(4, 3)
    ).to(accelerator)
    detector = ReAct(backbone=backbone, head=head)
    x = torch.randn(20, 3, 8, 8)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x, torch.zeros(20, dtype=torch.long)), batch_size=4
    )

    detector.fit(loader)

    assert isinstance(detector.threshold, float)
    assert detector(x[:5]).device == accelerator
