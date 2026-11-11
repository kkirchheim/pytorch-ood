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
    detector = Centroid(Model().to(META).features, weight=torch.ones(1))

    assert detector.device == CPU


def test_device_is_read_from_own_tensors_on_every_access():
    detector = Centroid(None, weight=torch.ones(1))
    assert detector.device == CPU

    detector.weight = detector.weight.to(META)

    assert detector.device == META


def test_zero_dim_cpu_tensor_does_not_define_the_device_but_is_moved():
    # PyTorch lets a 0-dim CPU tensor combine with tensors on any device
    detector = Centroid(None, weight=torch.tensor(2.0))
    assert detector.device is None

    detector.mu = torch.zeros(3, device=META)
    assert detector.device == META

    detector.to(META)
    assert detector.weight.device == META


@pytest.mark.parametrize(
    "head",
    [
        lambda m: m.fc,
        lambda m: m.fc.forward,
        lambda m: functools.partial(m.fc.forward),
        lambda m: nn.BatchNorm1d(2, affine=False).to(META),
    ],
    ids=["module", "bound method", "partial", "module with buffers only"],
)
def test_head_is_part_of_the_device(head):
    model = Model().to(META)

    assert WithHead(model.features, head(model)).device == META


def test_head_without_readable_device_is_ignored():
    model = Model().to(META)

    assert WithHead(model.features, lambda z: model.fc(z)).device is None


def test_nested_detector_is_part_of_the_device():
    outer = Centroid(None)
    outer.inner = Centroid(None, weight=torch.ones(1, device=META))

    assert outer.device == META


def _two_tensors():
    detector = Centroid(None, weight=torch.ones(1))
    detector.mu = torch.zeros(3, device=META)
    return detector


def _tensor_and_head():
    detector = WithHead(None, Model().fc)
    detector.mu = torch.zeros(3, device=META)
    return detector


def _nested_and_containers():
    outer = Centroid(None)
    outer.inner = Centroid(None, weight=torch.ones(1, device=META))
    outer.stats = [{"a": torch.zeros(1)}]
    return outer


@pytest.mark.parametrize(
    "build, named",
    [
        (_two_tensors, ["weight: cpu", "mu: meta"]),
        (_tensor_and_head, ["head: cpu (your head", "mu: meta (held by the detector"]),
        (_nested_and_containers, ["inner.weight: meta", "stats[0]['a']: cpu"]),
    ],
    ids=["two tensors", "tensor and head", "nested detector and containers"],
)
def test_sources_on_two_devices_raise_and_are_named(build, named):
    with pytest.raises(DeviceMismatchError) as error:
        build().device

    for text in named + ["detector.to("]:
        assert text in str(error.value)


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
    outer.inner = Centroid(None, weight=torch.ones(1))

    outer.to(META)

    assert outer.inner.weight.device == META


def test_to_replaces_a_parameter_only_if_it_moves():
    weight = nn.Parameter(torch.ones(2))
    detector = Centroid(None, weight=weight)

    assert detector.to(CPU).weight is weight

    detector.to(META)
    assert isinstance(detector.weight, nn.Parameter) and detector.weight.device == META


def test_to_on_a_detector_that_holds_nothing_remembers_nothing():
    detector = Centroid(None).to(META)

    assert detector.device is None
    assert detector.fit_features(torch.randn(4, 3), torch.zeros(4)).device == CPU


@pytest.mark.parametrize(
    "build, name",
    [
        (lambda m: Centroid(lambda x: m.features(x), weight=torch.ones(1)), "encoder"),
        (lambda m: WithHead(None, lambda z: m.fc(z)), "head"),
    ],
    ids=["model", "head"],
)
def test_to_warns_for_a_callable_it_cannot_move(build, name):
    model = Model()
    detector = build(model)

    with pytest.warns(UserWarning, match=f"could not move `{name}`"):
        detector.to(META)

    assert {p.device for p in model.parameters()} == {CPU}


def test_to_does_not_warn_for_plain_functions_that_are_not_declared():
    detector = Centroid(Model().features, weight=torch.ones(1))
    detector.score = lambda z: z

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        detector.to(META)


# --- representations ----------------------------------------------------------------------------


def test_representation_on_another_device_raises_and_nothing_is_moved():
    detector = Centroid(Model().features).fit_features(torch.randn(4, 3), torch.zeros(4))
    z = torch.randn(2, 3, device=META)

    with pytest.raises(DeviceMismatchError) as error:
        detector.predict_features(z)

    message = str(error.value)
    assert "z is on meta" in message and "mu: cpu" in message
    assert "z.to('cpu')" in message and "detector.to('meta') (this also moves" in message
    assert detector.mu.device == CPU


@pytest.mark.parametrize(
    "z_on, y_on, expected",
    [(META, META, "z is on meta"), (CPU, META, "y is on meta, but z is on cpu")],
    ids=["representation", "labels"],
)
def test_fit_data_on_another_device_raises(z_on, y_on, expected):
    detector = Centroid(None, weight=torch.ones(1))

    with pytest.raises(DeviceMismatchError, match=expected):
        detector.fit_features(torch.randn(4, 3, device=z_on), torch.zeros(4, device=y_on))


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


@pytest.mark.parametrize(
    "build, given, expected",
    [
        (lambda m: Centroid(None, weight=torch.ones(1, device=META)), None, META),
        (lambda m: Centroid(m.features), CPU, CPU),
        (lambda m: WithHead(m.features, lambda z: m.fc(z)), None, META),
        (lambda m: Centroid(m.features), None, None),
    ],
    ids=["detector device", "given device", "lambda head: the model's device", "no device"],
)
def test_drivers_send_cached_representations_to_the_scoring_device(build, given, expected):
    detector = build(Model().to(META))

    assert detector._scoring_device(given) == expected


# --- fit(loader) and raw inputs -----------------------------------------------------------------


@requires(cuda=1)
def test_fit_creates_state_where_the_model_returns_its_output(accelerator):
    detector = Centroid(Model().to(accelerator).features).fit(loader())

    assert detector.mu.device == accelerator
    assert detector(torch.randn(2, 4)).device == accelerator


@requires(cuda=1)
def test_fit_raises_if_the_detector_is_elsewhere_than_the_model(accelerator):
    detector = Centroid(Model().to(accelerator).features, weight=torch.ones(1))

    with pytest.raises(DeviceMismatchError, match=f"output of `encoder` is on {accelerator}") as e:
        detector.fit(loader())

    assert "weight: cpu" in str(e.value) and f"detector.to('{accelerator}')" in str(e.value)
    assert detector.to(accelerator).fit(loader()).device == accelerator


@requires(cuda=1)
def test_predict_raises_if_the_model_was_moved_after_fit(accelerator):
    model = Model()
    detector = Centroid(model.features).fit(loader())
    model.to(accelerator)

    with pytest.raises(DeviceMismatchError, match=f"output of `encoder` is on {accelerator}"):
        detector(torch.randn(2, 4))

    assert detector.to(accelerator)(torch.randn(2, 4)).device == accelerator


@requires(cuda=1)
def test_inputs_for_a_lambda_go_to_the_device_of_the_detector(accelerator):
    model = Model().to(accelerator)
    detector = Centroid(lambda x: model.features(x)).fit_features(
        torch.randn(4, 3, device=accelerator), torch.zeros(4, device=accelerator)
    )

    assert detector(torch.randn(2, 4)).device == accelerator


@pytest.mark.parametrize("own_code", [False, True], ids=["model called", "detector code"])
def test_device_error_in_a_model_call_says_where_the_inputs_were_sent(own_code):
    def fail(x):
        raise RuntimeError("Expected all tensors to be on the same device, but found two")

    detector = Centroid(fail)

    with pytest.raises(DeviceMismatchError) as error:
        detector._call_producer(torch.zeros(1, 4), call=fail if own_code else None)

    message = str(error.value)
    assert "stayed on cpu: no device could be read from `encoder`" in message
    # code of the detector may cause the mismatch itself, so the fix is not named there
    assert ("move the inputs or the model yourself" in message) != own_code
    assert isinstance(error.value.__cause__, RuntimeError)


def _on(device):
    return torch.randn(4, 3, device=device), torch.zeros(4, device=device)


def _stale_state(model, accelerator):
    # no device can be read from the head or the model, and the state is on two devices
    detector = Streaming(None, lambda z: model.fc(z))
    detector.weight = torch.ones(1, device=accelerator)
    detector.mu = torch.zeros(3)
    return detector.fit_features(*_on(accelerator)), accelerator


@requires(cuda=1)
@pytest.mark.parametrize(
    "fit",
    [
        lambda m, a: (Streaming(m.features, m.fc).fit(loader()), CPU),
        lambda m, a: (Streaming(m.features, lambda z: m.fc(z)).fit(loader()), CPU),
        lambda m, a: (Streaming(m.features).fit_features(*_on(CPU)), CPU),
        lambda m, a: (Streaming(lambda x: m.features(x.to(a))).fit(loader()), CPU),
        lambda m, a: (Streaming(None).fit_features(*_on(a)), a),
        _stale_state,
    ],
    ids=["head", "lambda head", "direct", "only the fit device", "no target", "stale state"],
)
def test_fit_that_accepts_any_device_puts_its_state_on_the_target(fit, accelerator):
    # the target: the heads' device, else the model's (or the detector's), else the fit device,
    # else the state stays with the data
    detector, seen_on = fit(Model().to(accelerator), accelerator)

    assert detector.seen_on == seen_on
    assert detector.mu.device == accelerator
    assert detector.device == accelerator


def _raise_out_of_memory(*args):
    raise torch.cuda.OutOfMemoryError("CUDA out of memory.")


def _out_of_memory_when_fitting():
    detector = Centroid(Model().features)
    detector._fit_placed(_raise_out_of_memory, CPU, torch.zeros(8, 3), torch.zeros(8))


def _out_of_memory_when_moved():
    detector = Streaming(None, Model().fc)
    detector._components_to = _raise_out_of_memory
    detector.fit_features(torch.zeros(8, 3), torch.zeros(8))


@pytest.mark.parametrize(
    "fail, expected",
    [
        (_out_of_memory_when_fitting, "call _raise_out_of_memory with CPU tensors"),
        (_out_of_memory_when_moved, "moving the fitted state of Streaming to cpu"),
    ],
    ids=["fitting", "moving the fitted state"],
)
def test_out_of_memory_in_fit_gets_a_hint(fail, expected):
    with pytest.raises(torch.cuda.OutOfMemoryError) as error:
        fail()

    message = str(error.value)
    assert expected in message and "TorchNearestNeighbors(device='cpu')" in message
    assert "info.html#devices" in message and "CUDA out of memory." in message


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
        lambda: nn.Conv2d(1, 1, 1, bias=False)(torch.zeros(1, 1, 2, 2, dtype=torch.float64)),
        lambda: torch.zeros(2) @ torch.zeros(3),
    ],
    ids=["shape", "dtype", "dtype, no bias", "matmul shape"],
)
def test_other_errors_are_not_taken_for_device_mismatches(fail):
    with pytest.raises(RuntimeError) as error:
        fail()

    assert not _device._is_device_error(error.value)


class StreamingLayers(StructuredDetector):
    """Takes its fit data on any device, through a fit method that no wrapper checks."""

    _fit_accepts_any_device = True
    _producer_name = "model"
    _head_names = ("head",)
    requires_fit = True

    def __init__(self, model, head):
        self.model = model
        self.head = head
        self.mu = None

    def fit(self, data_loader):
        z, y, fit_device = self._extract(data_loader)
        self._fit_placed(self.fit_structured, fit_device, z, y)
        return self

    def fit_structured(self, z, y):
        self.mu = z.mean(dim=0)
        return self

    def predict(self, x):
        raise NotImplementedError


@requires(cuda=1)
def test_fit_that_no_wrapper_checks_puts_its_state_on_the_target(accelerator):
    model = Model().to(accelerator)

    detector = StreamingLayers(model.features, model.fc).fit(loader())

    assert detector.mu.device == accelerator
    assert detector.device == accelerator


@requires(cuda=1)
def test_mismatch_with_a_head_that_cannot_be_checked_is_explained(accelerator):
    model = Model().to(accelerator)
    detector = WithHead(None, lambda z: model.fc(z))

    with pytest.raises(DeviceMismatchError, match="`head`, whose device cannot be read") as error:
        detector.predict_features(torch.randn(2, 3))

    assert "z on cpu" in str(error.value)
    assert detector.predict_features(torch.randn(2, 3, device=accelerator)).device == accelerator
