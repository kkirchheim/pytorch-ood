import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from pytorch_ood.api import DeviceMismatchError
from pytorch_ood.detector import Mahalanobis, MultiMahalanobis
from tests.helpers import requires


def _random_gaussians(n, d, n_classes, g):
    """Classes with distinct means and a random (correlated) shared covariance."""
    y = torch.arange(n) % n_classes
    mix = torch.randn(d, d, generator=g)
    return torch.randn(n, d, generator=g) @ mix + 3 * torch.randn(n_classes, d, generator=g)[y], y


@pytest.mark.parametrize("kwargs", [{}, {"eps": 1e-2}, {"use_pinv": True}], ids=str)
def test_layers_score_like_independent_mahalanobis_detectors(kwargs):
    """Each layer uses its own Gaussians: the score is the alpha-weighted sum of the scores of one
    Mahalanobis detector per layer."""
    g = torch.Generator().manual_seed(0)
    layers = [_random_gaussians(90, 6, 3, g) for _ in range(3)]
    y = layers[0][1]
    zs = [z for z, _ in layers]
    xs = [torch.randn(16, 6, generator=g) @ torch.randn(6, 6, generator=g) for _ in range(3)]
    alpha = [1.0, 2.0, 3.0]
    detector = MultiMahalanobis([torch.nn.Identity()] * 3, alpha=alpha, **kwargs).fit_structured(
        zs, y
    )
    expected = sum(
        a * Mahalanobis(None, **kwargs).fit_features(z, y).predict_features(x)
        for a, z, x in zip(alpha, zs, xs)
    )
    torch.testing.assert_close(detector.predict_structured(xs), expected)


def test_feature_maps_are_averaged_spatially():
    """Per-layer feature maps of shape B x C x H x W score like their spatial means, both in
    ``predict_structured`` and in ``predict``, where each layer gets the previous layer's output."""
    torch.manual_seed(0)
    layers = [torch.nn.Conv2d(3, 4, 3), torch.nn.Conv2d(4, 5, 3)]
    y = torch.arange(30) % 3
    images = torch.randn(30, 3, 8, 8) + torch.randn(3, 3, 1, 1)[y]
    detector = MultiMahalanobis(layers).fit(DataLoader(TensorDataset(images, y), batch_size=8))

    x = torch.randn(5, 3, 8, 8)
    with torch.no_grad():
        maps = [layers[0](x)]
        maps.append(layers[1](maps[0]))
    means = [m.mean(dim=(2, 3)) for m in maps]
    expected = detector.predict_structured(means)
    torch.testing.assert_close(detector.predict_structured(maps), expected)
    torch.testing.assert_close(detector.predict(x), expected)


@requires(cuda=1)
def test_fit_structured_checks_devices(accelerator):
    """fit_structured is not wrapped, so it checks itself: the labels have to be with the
    features, all layers on one device, and a fitted detector takes features only on its own."""
    g = torch.Generator().manual_seed(0)
    zs = [torch.randn(30, 4, generator=g), torch.randn(30, 5, generator=g)]
    y = torch.arange(30) % 3
    detector = MultiMahalanobis([torch.nn.Identity()] * 2)
    with pytest.raises(DeviceMismatchError, match="y is on"):
        detector.fit_structured(zs, y.to(accelerator))
    with pytest.raises(DeviceMismatchError, match=r"zs\[1\] is on"):
        detector.fit_structured([zs[0], zs[1].to(accelerator)], y)

    detector.fit_structured(zs, y)
    with pytest.raises(DeviceMismatchError, match=r"zs\[0\] is on"):
        detector.fit_structured([z.to(accelerator) for z in zs], y.to(accelerator))
    detector.to(accelerator).fit_structured([z.to(accelerator) for z in zs], y.to(accelerator))
    assert detector.device == accelerator


def test_device_argument_of_predict_structured_is_deprecated():
    g = torch.Generator().manual_seed(0)
    z, y = _random_gaussians(60, 4, 3, g)
    x = torch.randn(8, 4, generator=g)
    detector = MultiMahalanobis([torch.nn.Identity()]).fit_structured([z], y)
    expected = detector.predict_structured([x])

    with pytest.warns(DeprecationWarning, match="device"):
        scores = detector.predict_structured([x], device="cpu")

    torch.testing.assert_close(scores, expected)
