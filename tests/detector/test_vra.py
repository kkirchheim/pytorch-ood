import torch
from torch.utils.data import DataLoader, TensorDataset

from pytorch_ood.detector import VRA
from tests.helpers import requires


def test_fit_and_predict_with_spatial_feature_maps():
    """
    Regression test: fit() must preserve the (N, C, H, W) shape of feature maps
    from a real conv backbone (H, W > 1), since predict_feature_maps() clips
    un-flattened feature maps of that same shape.
    """
    backbone = torch.nn.Conv2d(3, 4, kernel_size=3, padding=1)
    head = torch.nn.Sequential(
        torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(4, 3)
    )
    detector = VRA(backbone=backbone, head=head)

    x = torch.randn(20, 3, 8, 8)
    y = torch.zeros(20, dtype=torch.long)
    loader = DataLoader(TensorDataset(x, y), batch_size=4)
    detector.fit(loader)

    scores = detector(torch.randn(5, 3, 8, 8))
    assert scores.shape == (5,)


def _conv_parts():
    backbone = torch.nn.Conv2d(3, 4, kernel_size=3, padding=1)
    head = torch.nn.Sequential(
        torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(4, 3)
    )
    return backbone, head


@requires(cuda=1)
def test_fit_loader_puts_thresholds_on_the_device_of_the_model(accelerator):
    backbone, head = _conv_parts()
    detector = VRA(backbone=backbone.to(accelerator), head=head.to(accelerator))
    x = torch.randn(20, 3, 8, 8)
    loader = DataLoader(TensorDataset(x, torch.zeros(20, dtype=torch.long)), batch_size=4)

    detector.fit(loader)

    assert detector._lower_threshold.device == accelerator
    assert detector._upper_threshold.device == accelerator
    assert detector(x[:5]).device == accelerator  # the raw input is sent to the model


@requires(cuda=1)
def test_fit_cpu_maps_with_head_on_accelerator(accelerator):
    backbone, head = _conv_parts()
    head = head.to(accelerator)
    detector = VRA(backbone=backbone, head=head)
    maps = torch.randn(20, 4, 8, 8)  # large sets stay on the CPU

    detector.fit_feature_maps(maps, torch.zeros(20, dtype=torch.long))

    assert detector._lower_threshold.device == accelerator
    assert detector.predict_feature_maps(maps.to(accelerator)).device == accelerator
    assert next(head.parameters()).device == accelerator
