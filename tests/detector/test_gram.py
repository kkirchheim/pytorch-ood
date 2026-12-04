import torch
from torch.utils.data import DataLoader, TensorDataset

from pytorch_ood.detector import Gram
from tests.helpers import requires
from tests.helpers.model import ConvClassifier


class InitGram:
    def __init__(self):
        nn = ConvClassifier(in_channels=3, num_outputs=2)

        class MyHead(torch.nn.Module):
            def __init__(self, classifier, pool):
                super(MyHead, self).__init__()
                self.classifier = classifier
                self.pool = pool
                self.flatten = torch.nn.Flatten()

            def forward(self, x):
                x = self.pool(x)
                x = self.flatten(x)
                x = self.classifier(x)
                return x

        self.model = Gram(MyHead(nn.classifier, nn.pool), [nn.layer1], 2, [1])


def test_scores_non_negative():
    """
    Deviations are sums of relu terms, so scores must be non-negative.
    """
    torch.manual_seed(123)
    model = InitGram().model
    y = torch.cat([torch.zeros(50, dtype=torch.int), torch.ones(50, dtype=torch.int)])
    x = torch.randn(size=(100, 3, 16, 16))
    model.fit(DataLoader(TensorDataset(x, y), batch_size=16))

    scores = model(x)
    assert (scores >= 0).all()


def test_score_direction():
    """
    Inputs whose gram statistics fall far outside the training bounds must
    receive higher outlier scores than the fitting data (higher = more OOD).
    The previous implementation returned inverted scores.
    """
    torch.manual_seed(123)
    from pytorch_ood.metrics import OODMetrics

    model = InitGram().model
    y = torch.cat([torch.zeros(50, dtype=torch.int), torch.ones(50, dtype=torch.int)])
    x_in = torch.randn(size=(100, 3, 16, 16))
    model.fit(DataLoader(TensorDataset(x_in, y), batch_size=16))

    x_out = 10.0 * torch.randn(size=(100, 3, 16, 16))

    scores_in = model(x_in)
    scores_out = model(x_out)

    assert scores_out.mean().item() > scores_in.mean().item()

    metrics = OODMetrics()
    metrics.update(
        torch.cat([scores_in, scores_out]),
        torch.cat([torch.zeros(100), -torch.ones(100)]),
    )
    assert metrics.compute()["AUROC"] > 0.95


@requires(cuda=1)
def test_fit_with_labels_on_the_accelerator(accelerator):
    """The statistics are collected on the CPU, also from a loader that yields labels on the
    accelerator, and placed on the device of the model."""
    torch.manual_seed(123)
    y = torch.cat([torch.zeros(50, dtype=torch.long), torch.ones(50, dtype=torch.long)])
    x = torch.randn(size=(100, 3, 16, 16))
    expected = InitGram().model.fit(DataLoader(TensorDataset(x, y), batch_size=16))

    detector = InitGram().model
    detector.head.load_state_dict(expected.head.state_dict())
    detector.feature_layers[0].load_state_dict(expected.feature_layers[0].state_dict())
    detector.to(accelerator)
    detector.fit(DataLoader(TensorDataset(x, y.to(accelerator)), batch_size=16))

    assert detector.device == accelerator
    scores = detector(x)
    assert scores.device == accelerator
    torch.testing.assert_close(scores.cpu(), expected(x), rtol=1e-4, atol=1e-4)
