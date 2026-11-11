import pytest
import torch

from pytorch_ood.api import DeviceMismatchError
from pytorch_ood.detector import ASH
from pytorch_ood.detector.ash import ash_s
from tests.helpers import requires


def _old_in_place(x, percentile, variant):
    """The previous in-place implementation, as reference for the values."""
    b, c, h, w = x.shape
    s1 = x.sum(dim=[1, 2, 3])
    n = x.shape[1:].numel()
    k = n - int(round(n * percentile))
    t = x.view((b, c * h * w))
    v, i = torch.topk(t, k, dim=1)
    if variant == "ash-b":
        v = (s1 / k).unsqueeze(dim=1).expand(v.shape)
    t.zero_().scatter_(dim=1, index=i, src=v)
    if variant == "ash-s":
        x = x * torch.exp((s1 / x.sum(dim=[1, 2, 3]))[:, None, None, None])
    return x


class TestASHOutOfPlace:
    variants = ["ash-p", "ash-b", "ash-s"]

    @staticmethod
    def _detector(variant):
        return ASH(backbone=None, head=lambda f: f.mean(dim=(2, 3)), variant=variant)

    @pytest.mark.parametrize("variant", variants)
    def test_input_unchanged(self, variant):
        x = torch.rand(4, 8, 5, 5)
        before = x.clone()
        self._detector(variant).predict_feature_maps(x)
        assert torch.equal(x, before)

    @pytest.mark.parametrize("variant", variants)
    def test_same_values_as_in_place_version(self, variant):
        torch.manual_seed(0)
        x = torch.rand(4, 8, 5, 5)
        detector = self._detector(variant)
        torch.testing.assert_close(detector.ash(x, 0.65), _old_in_place(x.clone(), 0.65, variant))


def test_all_zero_input():
    x = torch.rand(3, 4, 5, 5)
    x[1] = 0
    out = ash_s(x, 0.65)
    assert torch.isfinite(out).all()
    assert torch.equal(out[1], torch.zeros_like(out[1]))
    # the other samples are unaffected
    expected = _old_in_place(x[[0, 2]].clone(), 0.65, "ash-s")
    torch.testing.assert_close(out[[0, 2]], expected)


def test_full_pruning():
    x = torch.rand(3, 4, 5, 5)
    out = ash_s(x, 1.0)
    assert torch.equal(out, torch.zeros_like(x))


@requires(cuda=1)
def test_head_on_accelerator_is_checked_not_moved(accelerator):
    head = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(4 * 2 * 2, 3)).to(accelerator)
    detector = ASH(backbone=torch.nn.Identity(), head=head)
    maps = torch.randn(5, 4, 2, 2)

    with pytest.raises(DeviceMismatchError):
        detector.predict_feature_maps(maps)

    assert detector.predict_feature_maps(maps.to(accelerator)).device == accelerator
    assert next(head.parameters()).device == accelerator
