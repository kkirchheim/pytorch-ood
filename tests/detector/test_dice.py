import torch

from pytorch_ood.detector import DICE


def test_weights_are_copied(seed: torch.Generator):
    w = torch.randn(3, 8, generator=seed)
    b = torch.randn(3, generator=seed)
    expected = w.clone(), b.clone()
    detector = DICE(None, w, b, p=0.5)

    w.add_(1)
    b.add_(1)

    torch.testing.assert_close(detector.weight, expected[0])
    torch.testing.assert_close(detector.bias, expected[1])
