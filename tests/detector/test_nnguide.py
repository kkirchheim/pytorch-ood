import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from pytorch_ood.api import DeviceMismatchError
from pytorch_ood.detector import NNGuide
from pytorch_ood.utils import TorchNearestNeighbors
from tests.helpers import ClassificationModel, requires


def _reference_scores(head, z_train, z, k):
    # the paper, written out: normalized training features scaled by their energy, mean of the
    # k largest inner products with the normalized input features, times the energy of the input
    def energy(features):
        return torch.logsumexp(head(features), dim=1)

    def normalize(features):
        return features / features.norm(dim=1, keepdim=True)

    bank = normalize(z_train) * energy(z_train)[:, None]
    scores = []
    for zi in z:
        similarities = sorted((normalize(zi[None]) @ bank.T)[0].tolist(), reverse=True)
        guidance = sum(similarities[:k]) / k
        scores.append(-guidance * energy(zi[None])[0])
    return torch.stack(scores)


class TestNNGuideReference:
    def setup_method(self):
        torch.manual_seed(0)
        self.head = torch.nn.Linear(6, 4)
        self.z_train = torch.randn(200, 6)
        self.z = torch.randn(16, 6)

    @pytest.mark.parametrize("k", (1, 5, 10))
    def test_matches_reference(self, k):
        detector = NNGuide(encoder=None, head=self.head, k=k)
        detector.fit_features(self.z_train, torch.zeros(200, dtype=torch.long))
        with torch.no_grad():
            expected = _reference_scores(self.head, self.z_train, self.z, k)
        torch.testing.assert_close(detector.predict_features(self.z), expected)

    def test_chunks_do_not_change_scores(self):
        labels = torch.zeros(200, dtype=torch.long)
        expected = NNGuide(encoder=None, head=self.head, k=10).fit_features(self.z_train, labels)
        search = TorchNearestNeighbors(metric="inner_product", batch_size=3)
        detector = NNGuide(encoder=None, head=self.head, k=10, search=search)
        detector.fit_features(self.z_train, labels, batch_size=7)
        torch.testing.assert_close(
            detector.predict_features(self.z), expected.predict_features(self.z)
        )

    def test_head_without_a_device(self):
        """A lambda head has no readable device: the blocks stay where the features are."""
        labels = torch.zeros(200, dtype=torch.long)
        expected = NNGuide(None, self.head, k=5).fit_features(self.z_train, labels)
        detector = NNGuide(None, lambda z: self.head(z), k=5).fit_features(self.z_train, labels)
        assert detector.device is None
        torch.testing.assert_close(
            detector.predict_features(self.z), expected.predict_features(self.z)
        )


@requires(cuda=1)
def test_lambda_head_with_a_model_on_the_accelerator(accelerator):
    """The head has no readable device: fit data of any device is accepted, inputs are scored where
    the model is, and ``to`` warns that it cannot move the head."""
    model = ClassificationModel().eval().to(accelerator)
    detector = NNGuide(model.features, head=lambda z: model.classifier(z), k=3)
    x = torch.randn(24, 10)
    loader = DataLoader(TensorDataset(x, torch.arange(24) % 3), batch_size=6)

    detector.fit(loader)

    assert detector.device is None
    assert detector(x[:5].to(accelerator)).device == accelerator
    with pytest.warns(UserWarning, match="could not move"):
        detector.to(accelerator)


@requires(cuda=1)
def test_fit_features_sends_blocks_to_the_head(accelerator):
    """CPU features with a head on the accelerator: the blocks are scored by the head where it is,
    and the bank of an unpinned search ends there too."""
    head = torch.nn.Linear(6, 4).to(accelerator)
    detector = NNGuide(None, head, k=3, search=TorchNearestNeighbors(metric="inner_product"))
    detector.fit_features(torch.randn(50, 6), torch.zeros(50, dtype=torch.long), batch_size=16)
    assert detector.search.reference.device == accelerator
    with pytest.raises(DeviceMismatchError, match="z is on cpu"):
        detector.predict_features(torch.randn(4, 6))


def test_device_argument_of_fit_is_deprecated():
    g = torch.Generator().manual_seed(0)
    model = ClassificationModel().eval()
    loader = DataLoader(
        TensorDataset(torch.randn(40, 10, generator=g), torch.arange(40) % 3), batch_size=20
    )
    x = torch.randn(8, 10, generator=g)
    expected = NNGuide(model.features, model.classifier, k=3).fit(loader)(x)

    with pytest.warns(DeprecationWarning, match="device"):
        detector = NNGuide(model.features, model.classifier, k=3).fit(loader, device="cpu")

    torch.testing.assert_close(detector(x), expected)
