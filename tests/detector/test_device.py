"""
Device handling of the detector base classes, on small detectors defined here. What holds for
every detector in the library is in ``test_contract.py``.

Tests without ``@requires`` use the ``meta`` device as the "other" device: tensors on it have a
device and no data, which is enough where nothing is computed.
"""

import functools
import warnings

import pytest
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from pytorch_ood import _device
from pytorch_ood.api import DeviceMismatchError, FeaturesDetector, StructuredDetector
from tests.helpers import requires

CPU = torch.device("cpu")
META = torch.device("meta")


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Linear(4, 3)
        self.fc = nn.Linear(3, 2)

    def features(self, x: Tensor) -> Tensor:
        return self.body(x)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc(self.body(x))


class Centroid(FeaturesDetector):
    """Distance to the mean of the fit features, scaled by a weight given at construction."""

    requires_fit = True

    def __init__(self, encoder, weight=None):
        self.encoder = encoder
        self.weight = weight
        self.mu = None

    def fit_features(self, z, y):
        self.mu = z.mean(dim=0)
        return self

    def predict_features(self, z):
        scores = (z - self.mu).norm(dim=1)
        return scores if self.weight is None else scores * self.weight


class WithHead(FeaturesDetector):
    _head_names = ("head",)

    def __init__(self, encoder, head):
        self.encoder = encoder
        self.head = head

    def predict_features(self, z):
        return -self.head(z).max(dim=1).values


class Streaming(Centroid):
    """Takes its fit data on any device."""

    _fit_accepts_any_device = True
    _head_names = ("head",)

    def __init__(self, encoder, head=None):
        super().__init__(encoder)
        self.head = head
        self.seen_on = None

    def fit_features(self, z, y):
        self.seen_on = z.device
        self.mu = z.mean(dim=0)
        return self


class Layers(StructuredDetector):
    def __init__(self):
        self.mu = [torch.zeros(3), torch.zeros(3)]

    def predict(self, x):
        raise NotImplementedError

    def predict_structured(self, logits, zs):
        return sum((z - mu).norm(dim=1) for z, mu in zip(zs, self.mu))


def loader(n: int = 12) -> DataLoader:
    g = torch.Generator().manual_seed(0)
    return DataLoader(TensorDataset(torch.randn(n, 4, generator=g), torch.arange(n) % 2), 4)


# --- the device of a detector -------------------------------------------------------------------


def test_device_is_none_without_tensors_and_head():
    assert Centroid(Model().features).device is None


def test_producer_is_not_part_of_the_device():
    detector = Centroid(Model().to(META).features, weight=torch.ones(()))

    assert detector.device == CPU


def test_device_is_read_from_own_tensors_on_every_access():
    detector = Centroid(None, weight=torch.ones(()))
    assert detector.device == CPU

    detector.weight = detector.weight.to(META)

    assert detector.device == META


@pytest.mark.parametrize(
    "head",
    [
        lambda m: m.fc,
        lambda m: m.fc.forward,
        lambda m: functools.partial(m.fc.forward),
    ],
    ids=["module", "bound method", "partial"],
)
def test_head_is_part_of_the_device(head):
    model = Model().to(META)

    assert WithHead(model.features, head(model)).device == META


def test_head_without_readable_device_is_ignored():
    model = Model().to(META)

    assert WithHead(model.features, lambda z: model.fc(z)).device is None


def test_state_on_two_devices_raises_and_names_both():
    detector = Centroid(None, weight=torch.ones(()))
    detector.mu = torch.zeros(3, device=META)

    with pytest.raises(DeviceMismatchError) as error:
        detector.device

    assert "weight: cpu" in str(error.value) and "mu: meta" in str(error.value)
    assert "detector.to(" in str(error.value)


def test_state_and_head_on_two_devices_raise():
    detector = WithHead(None, Model().fc)
    detector.mu = torch.zeros(3, device=META)

    with pytest.raises(DeviceMismatchError, match="your head"):
        detector.device


def test_nested_detector_and_containers_are_part_of_the_device():
    outer = Centroid(None)
    outer.inner = Centroid(None, weight=torch.ones((), device=META))
    assert outer.device == META

    outer.stats = [{"a": torch.zeros(1)}]
    with pytest.raises(DeviceMismatchError, match=r"inner\.weight: meta"):
        outer.device


# --- to() ---------------------------------------------------------------------------------------


def test_to_moves_state_model_and_head():
    model = Model()
    detector = WithHead(model.features, model.fc.forward)
    detector.mu = [torch.zeros(3)]
    mu = detector.mu

    assert detector.to(META) is detector

    assert detector.device == META
    assert detector.mu is mu and mu[0].device == META
    assert {p.device for p in model.parameters()} == {META}


def test_to_moves_nested_detectors():
    outer = Centroid(None)
    outer.inner = Centroid(None, weight=torch.ones(()))

    outer.to(META)

    assert outer.inner.weight.device == META


def test_to_on_a_detector_that_holds_nothing_remembers_nothing():
    detector = Centroid(None).to(META)

    assert detector.device is None
    assert detector.fit_features(torch.randn(4, 3), torch.zeros(4)).device == CPU


def test_to_warns_for_a_callable_it_cannot_move():
    model = Model()
    detector = Centroid(lambda x: model.features(x), weight=torch.ones(()))

    with pytest.warns(UserWarning, match="could not move `encoder`"):
        detector.to(META)

    assert detector.weight.device == META
    assert next(model.parameters()).device == CPU


def test_to_does_not_warn_for_plain_functions_that_are_not_declared():
    detector = Centroid(Model().features, weight=torch.ones(()))
    detector.score = lambda z: z

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        detector.to(META)


# --- representations ----------------------------------------------------------------------------


def test_representation_on_another_device_raises_and_nothing_is_moved():
    detector = Centroid(None).fit_features(torch.randn(4, 3), torch.zeros(4))
    z = torch.randn(2, 3, device=META)

    with pytest.raises(DeviceMismatchError) as error:
        detector.predict_features(z)

    message = str(error.value)
    assert "z is on meta" in message and "mu: cpu" in message
    assert "Move z to cpu" in message and "detector.to('meta')" in message
    assert detector.mu.device == CPU


def test_fit_representation_on_another_device_raises():
    detector = Centroid(None, weight=torch.ones(()))

    with pytest.raises(DeviceMismatchError, match="z is on meta"):
        detector.fit_features(torch.randn(4, 3, device=META), torch.zeros(4, device=META))


def test_labels_on_another_device_than_the_representation_raise():
    with pytest.raises(DeviceMismatchError, match="y is on meta, but z is on cpu"):
        Centroid(None).fit_features(torch.randn(4, 3), torch.zeros(4, device=META))


def test_detector_without_a_device_takes_representations_as_they_come():
    detector = WithHead(None, lambda z: z)

    assert detector.predict_features(torch.randn(2, 3)).device == CPU


def test_nested_tensors_are_checked():
    detector = Layers()
    zs = [torch.zeros(2, 3), torch.zeros(2, 3, device=META)]

    with pytest.raises(DeviceMismatchError, match=r"zs\[1\] is on meta"):
        detector.predict_structured(torch.zeros(2, 2), zs)


def test_features_for_a_head_on_another_device_raise():
    detector = WithHead(None, Model().to(META).fc)

    with pytest.raises(DeviceMismatchError, match="head: meta"):
        detector.predict_features(torch.randn(2, 3))


# --- fit(loader) and raw inputs -----------------------------------------------------------------


@requires(cuda=1)
def test_fit_creates_state_where_the_model_returns_its_output(accelerator):
    detector = Centroid(Model().to(accelerator).features).fit(loader())

    assert detector.mu.device == accelerator
    assert detector(torch.randn(2, 4)).device == accelerator


@requires(cuda=1)
def test_fit_raises_if_the_detector_is_elsewhere_than_the_model(accelerator):
    detector = Centroid(Model().to(accelerator).features, weight=torch.ones(()))

    with pytest.raises(DeviceMismatchError, match="output of `encoder` is on cuda:0") as error:
        detector.fit(loader())

    assert "weight: cpu" in str(error.value) and "detector.to('cuda:0')" in str(error.value)
    assert detector.to(accelerator).fit(loader()).device == accelerator


@requires(cuda=1)
def test_predict_raises_if_the_model_was_moved_after_fit(accelerator):
    model = Model()
    detector = Centroid(model.features).fit(loader())
    model.to(accelerator)

    with pytest.raises(DeviceMismatchError, match="output of `encoder` is on cuda:0"):
        detector(torch.randn(2, 4))

    assert detector.to(accelerator)(torch.randn(2, 4)).device == accelerator


@requires(cuda=1)
def test_inputs_for_a_lambda_go_to_the_device_of_the_detector(accelerator):
    model = Model().to(accelerator)
    detector = Centroid(lambda x: model.features(x)).fit_features(
        torch.randn(4, 3, device=accelerator), torch.zeros(4, device=accelerator)
    )

    assert detector(torch.randn(2, 4)).device == accelerator


@requires(cuda=1)
def test_failing_model_call_says_where_the_inputs_were_sent(accelerator):
    model = Model().to(accelerator)
    detector = Centroid(lambda x: model.features(x))

    with pytest.raises(DeviceMismatchError) as error:
        detector.fit(loader())

    assert "stayed on cpu" in str(error.value) and "no device could be read" in str(error.value)
    assert isinstance(error.value.__cause__, RuntimeError)


@requires(cuda=1)
def test_fit_that_accepts_any_device_gets_the_set_on_the_cpu(accelerator):
    model = Model().to(accelerator)

    with_head = Streaming(model.features, model.fc).fit(loader())
    without_head = Streaming(model.features).fit(loader())
    direct = Streaming(None, model.fc).fit_features(torch.randn(4, 3), torch.zeros(4))

    for detector in (with_head, without_head, direct):
        assert detector.seen_on == CPU
        assert detector.mu.device == accelerator


def test_fit_that_accepts_any_device_keeps_state_with_the_data_without_a_head():
    detector = Streaming(None).fit_features(torch.randn(4, 3), torch.zeros(4))

    assert detector.mu.device == CPU


def test_out_of_memory_in_fit_gets_a_hint():
    detector = Centroid(Model().features)

    def fit(z, y):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory.")

    with pytest.raises(torch.cuda.OutOfMemoryError, match="fit_features / fit_logits") as error:
        detector._fit_placed(fit, CPU, torch.zeros(8, 3), torch.zeros(8))

    assert "CUDA out of memory." in str(error.value)


# --- recognising device mismatches --------------------------------------------------------------


def _conv(a, c):
    nn.Conv2d(1, 1, 1).to(c)(torch.zeros(1, 1, 2, 2, device=a))


@requires(cuda=1)
@pytest.mark.parametrize(
    "fail",
    [
        lambda a, c: nn.Linear(2, 2).to(c)(torch.zeros(1, 2, device=a)),
        lambda a, c: _conv(a, c),
        lambda a, c: _conv(c, a),
        lambda a, c: torch.zeros(4, device=c)[torch.zeros(4, dtype=torch.bool, device=a)],
        lambda a, c: nn.LSTM(2, 2).to(c)(torch.zeros(1, 1, 2, device=a)),
    ],
    ids=["linear", "conv, weight on cpu", "conv, input on cpu", "mask", "lstm"],
)
def test_device_mismatches_are_recognised(fail, accelerator):
    with pytest.raises(RuntimeError) as error:
        fail(accelerator, CPU)

    assert _device._is_device_error(error.value)


@pytest.mark.parametrize(
    "fail",
    [
        lambda: nn.Linear(2, 2)(torch.zeros(1, 3)),
        lambda: nn.Conv2d(1, 1, 1)(torch.zeros(1, 1, 2, 2, dtype=torch.float64)),
        lambda: torch.zeros(2) @ torch.zeros(3),
    ],
    ids=["shape", "dtype", "matmul shape"],
)
def test_other_errors_are_not_taken_for_device_mismatches(fail):
    with pytest.raises(RuntimeError) as error:
        fail()

    assert not _device._is_device_error(error.value)
