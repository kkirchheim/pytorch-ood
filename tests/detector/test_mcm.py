import torch
import torch.nn.functional as F

from pytorch_ood.detector import MCM


def test_text_embeddings_are_copied(seed: torch.Generator):
    text_embeddings = F.normalize(torch.randn(3, 10, generator=seed), dim=-1)
    z = torch.randn(4, 10, generator=seed)
    detector = MCM(None, text_embeddings=text_embeddings)
    expected = detector.predict_features(z)

    text_embeddings.neg_()

    torch.testing.assert_close(detector.predict_features(z), expected)
