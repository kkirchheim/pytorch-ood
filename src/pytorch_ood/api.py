import functools
import inspect
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Callable, ClassVar, Dict, FrozenSet, Iterable, List, Optional, Tuple

import torch
from torch import Tensor
from torch.utils.data import DataLoader
from typing_extensions import Self

from . import _device
from ._device import DeviceMismatchError as DeviceMismatchError  # re-exported

log = logging.getLogger(__name__)

_NAMED = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)


class RequiresFittingException(Exception):
    """
    Raised when predict is called on a detector that has not been fitted.
    """

    def __init__(self, msg="You have to call fit() before predict()"):
        super(RequiresFittingException, self).__init__(msg)


class ModelNotSetException(ValueError):
    """
    Raised when predict() or fit() needs a model but none was given.
    """

    def __init__(self, msg="When using predict(), model must not be None"):
        super(ModelNotSetException, self).__init__(msg)


class ModelModeException(ValueError):
    """
    Raised when a detector cannot use the model in its current training or evaluation mode.
    Detectors do not change the mode of a model, so set it yourself, usually with ``model.eval()``.
    """


# -- Component metadata --------------------------------------------------------
# Detectors, training objectives, datasets and benchmarks carry a class attribute
# ``info`` with one of the records below. The documentation renders badges, links and
# comparison tables from it, and the tests check the claims it makes.


class Task(str, Enum):
    """
    Granularity at which inputs are labeled or scored as in- or out-of-distribution.
    """

    #: one label or outlier score per input, e.g. a :math:`B \times C` logit tensor
    CLASSIFICATION = "classification"
    #: one label or outlier score per pixel, e.g. a :math:`B \times C \times H \times W` logit tensor
    SEGMENTATION = "segmentation"


class Representation(str, Enum):
    """
    What a component is applied to. For detectors, this follows from their base
    class (see :doc:`/core_api/detectors`); training objectives list it in their ``info``.
    """

    #: model outputs before the softmax
    LOGITS = "logits"
    #: pooled features of the penultimate layer, shape :math:`B \times D`
    FEATURES = "features"
    #: activations of a convolutional layer, shape :math:`B \times C \times H \times W`
    FEATURE_MAPS = "feature maps"
    #: activations of several layers at once
    LAYERS = "several layers"
    #: distances to class centers
    DISTANCES = "distances"
    #: a separately predicted confidence
    CONFIDENCE = "confidence"
    #: the model's original inputs, e.g. to compute gradients with respect to them or to
    #: sample with dropout
    INPUTS = "model inputs"


class Role(str, Enum):
    """
    The part a dataset usually plays in OOD detection experiments.
    """

    #: in-distribution data that models are trained and evaluated on
    IN_DISTRIBUTION = "in-distribution"
    #: out-of-distribution data used only for evaluation
    OOD_TEST = "OOD test set"
    #: in-distribution data under distribution shift, e.g. corruptions
    DISTRIBUTION_SHIFT = "distribution shift"
    #: example outliers used during training, e.g. for Outlier Exposure
    AUXILIARY_OUTLIERS = "auxiliary outliers"
    #: in- and out-of-distribution samples in one dataset, e.g. anomaly segmentation benchmarks
    BENCHMARK = "benchmark"


@dataclass(frozen=True)
class Paper:
    """
    The publication that introduced a component.
    """

    #: title of the publication
    title: str
    #: short venue name, e.g. ``"NeurIPS"`` or ``"arXiv"``
    venue: str
    #: year of publication
    year: int
    #: link to the publication
    url: str
    #: reference implementation by the authors, if public
    code: Optional[str] = None


def _frozen(values: Iterable) -> FrozenSet:
    return values if isinstance(values, frozenset) else frozenset(values)


@dataclass(frozen=True)
class DetectorInfo:
    """
    Metadata of an OOD detector, see :attr:`pytorch_ood.api.Detector.info`.
    """

    #: tasks the detector supports; checked by the test suite
    tasks: FrozenSet[Task]
    #: publication that introduced the detector; ``None`` for baselines without one
    paper: Optional[Paper] = None
    #: whether the implementation was written with an AI coding assistant
    ai_coded: bool = False

    def __post_init__(self):
        object.__setattr__(self, "tasks", _frozen(self.tasks))


@dataclass(frozen=True)
class LossInfo:
    """
    Metadata of a training objective.
    """

    #: tasks the objective supports; checked by the test suite
    tasks: FrozenSet[Task]
    #: what the objective is applied to, e.g. logits, or logits and features
    inputs: FrozenSet[Representation]
    #: whether the objective takes example outliers (targets :math:`< 0`, e.g. auxiliary OOD
    #: data) during training; unsupervised objectives only take in-distribution data, possibly
    #: synthesizing outliers from it internally
    supervised: bool
    #: publication that introduced the objective; ``None`` for baselines without one
    paper: Optional[Paper] = None
    #: whether the implementation was written with an AI coding assistant
    ai_coded: bool = False

    def __post_init__(self):
        object.__setattr__(self, "tasks", _frozen(self.tasks))
        object.__setattr__(self, "inputs", _frozen(self.inputs))


@dataclass(frozen=True)
class DatasetInfo:
    """
    Metadata of a dataset.
    """

    #: granularity of the labels
    task: Task
    #: SPDX identifier (e.g. ``"CC-BY-4.0"``) or short description of the license or terms
    #: of use; ``None`` if no license statement is known
    license: Optional[str]
    #: parts the dataset usually plays in OOD experiments; empty where no usage is established
    roles: FrozenSet[Role] = frozenset()
    #: publication that introduced the dataset, if any
    paper: Optional[Paper] = None
    #: project page of the dataset, if any
    homepage: Optional[str] = None
    #: whether the implementation was written with an AI coding assistant
    ai_coded: bool = False

    def __post_init__(self):
        object.__setattr__(self, "roles", _frozen(self.roles))


@dataclass(frozen=True)
class BenchmarkInfo:
    """
    Metadata of a benchmark, see :attr:`pytorch_ood.benchmark.Benchmark.info`.
    """

    #: publication whose evaluation protocol the benchmark reproduces
    paper: Paper
    #: tasks the benchmark evaluates
    tasks: FrozenSet[Task]
    #: whether the implementation was written with an AI coding assistant
    ai_coded: bool = False

    def __post_init__(self):
        object.__setattr__(self, "tasks", _frozen(self.tasks))


# -- Detectors ------------------------------------------------------------------


def _named_arguments(signature: inspect.Signature, bound: inspect.BoundArguments):
    """The arguments of a call as pairs ``(name, value)``, without ``self``."""
    for name, value in list(bound.arguments.items())[1:]:
        kind = signature.parameters[name].kind
        if kind is inspect.Parameter.VAR_KEYWORD:
            yield from value.items()
        elif kind is inspect.Parameter.VAR_POSITIONAL:
            yield from ((f"{name}[{i}]", v) for i, v in enumerate(value))
        else:
            yield name, value


def _wrap_predict_method(cls: type, name: str) -> None:
    """
    Wraps the method ``name`` if ``cls`` itself defines it, so that it runs under
    :class:`torch.no_grad`, which makes scores non-differentiable, and raises
    :class:`DeviceMismatchError` if a tensor argument (also in lists and tuples) is not on the
    detector's device. Nothing is moved.
    """
    method = cls.__dict__.get(name)
    if method is None:
        return
    signature = inspect.signature(method)

    # functools.wraps also sets __wrapped__, so that inspect.signature (and the docs) show
    # the parameters of the wrapped method instead of *args, **kwargs
    @functools.wraps(method)
    def wrapped(self, *args, **kwargs):
        # the names of the arguments are only needed for the error
        if not _device.on_one_device(self, (*args, *kwargs.values())):
            bound = signature.bind(self, *args, **kwargs)
            _device.check_device(self, list(_named_arguments(signature, bound)))
        try:
            with torch.no_grad():
                return method(self, *args, **kwargs)
        except RuntimeError as error:
            bound = signature.bind(self, *args, **kwargs)
            explained = _device.explain_head_error(
                self, error, list(_named_arguments(signature, bound))
            )
            if explained is None:
                raise
            raise explained from error

    setattr(cls, name, wrapped)


def _wrap_fit_method(cls: type, name: str) -> None:
    """
    Wraps the method ``name(representation, labels, ...)`` if ``cls`` itself defines it, so that

    - it raises :class:`DeviceMismatchError` if the representation is not on the detector's
      device, or the labels are not on the device of the representation. Nothing is moved.
      Classes with ``_fit_accepts_any_device`` take the representation on any device; their
      state is moved afterwards, see ``_device.fit_target``.
    - it receives only the ID rows of both, unless the detector sets ``_fit_uses_ood``. Warns if
      rows were dropped and raises :class:`ValueError` if no ID row is left.

    Gradients stay enabled.

    :raises TypeError: if the method does not name these two parameters
    """
    method = cls.__dict__.get(name)
    if method is None:
        return

    signature = inspect.signature(method)
    parameters = list(signature.parameters.values())[1:3]
    if len(parameters) < 2 or any(p.kind not in _NAMED for p in parameters):
        raise TypeError(
            f"{method.__qualname__} must take the representation and the labels as its first "
            f"two parameters, e.g. fit_features(self, z, y), got {signature}"
        )
    representation, labels = (p.name for p in parameters)

    @functools.wraps(method)
    def wrapped(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        y = bound.arguments.get(labels)
        flagged = self._fit_accepts_any_device
        _device.check_device(
            self,
            [(representation, bound.arguments[representation])],
            labels=(labels, y),
            against_detector=not flagged,
        )
        # read before the fit, which may replace the state it is read from
        target = _device.fit_target(self) if flagged else None
        if not self._fit_uses_ood and isinstance(y, Tensor):
            from .utils.utils import _id_rows_for_fit

            bound.arguments[representation], bound.arguments[labels] = _id_rows_for_fit(
                bound.arguments[representation], y
            )
        try:
            result = method(*bound.args, **bound.kwargs)
        except RuntimeError as error:
            explained = _device.explain_head_error(
                self, error, [(representation, bound.arguments[representation])]
            )
            if explained is None:
                raise
            raise explained from error
        if flagged:
            self._move_fitted(target, name, (bound.arguments[representation],))
        return result

    setattr(cls, name, wrapped)


class Detector(ABC):
    """
    Root public API for out-of-distribution detectors.

    Every detector supports ``predict(x)`` on raw model inputs and a generic
    ``fit(data_loader)`` entry point. Semantic subclasses refine
    this contract with alternate representation-specific methods such as
    ``predict_logits(...)`` or ``predict_features(...)``.

    **Devices.** A detector computes on one device, see :attr:`device`. Representations passed
    to ``predict_<kind>`` and ``fit_<kind>`` have to be on it, otherwise
    :class:`DeviceMismatchError` is raised; raw inputs are sent to the model. :meth:`to` moves
    a detector.
    """

    requires_fit = False  #: Whether ``fit(...)`` must be called before scoring.

    hyperparameter_space: Dict[str, List] = {}
    """
    Search space for hyperparameter optimization, mapping each tunable hyperparameter
    name to the list of candidate values to try. Empty for detectors without tunable
    hyperparameters. Used by :class:`pytorch_ood.utils.GridSearch`.
    """

    info: ClassVar[Optional[DetectorInfo]] = None
    """
    Metadata of the detector: the paper that introduced it, the tasks it supports,
    and so on (see :doc:`/core_api/metadata`). Every detector in
    :mod:`pytorch_ood.detector` defines its own.
    """

    #: The attribute that computes the representation from raw inputs (``model``, ``encoder``,
    #: ``backbone``), or ``None`` if there is none. It may hold a list of modules. It belongs to
    #: the user: only :meth:`to` moves it, and it is not part of :attr:`device`.
    _producer_name: ClassVar[Optional[str]] = None

    #: Attributes that hold a callable of the user which receives the representation (``head``).
    #: Only :meth:`to` moves them; they are part of :attr:`device`.
    _head_names: ClassVar[Tuple[str, ...]] = ()

    #: Whether fitting uses OOD samples (labels below zero). If ``False``, ``fit(...)`` and
    #: ``fit_<kind>(...)`` ignore them with a warning, and raise :class:`ValueError` if no ID
    #: sample is left.
    _fit_uses_ood: ClassVar[bool] = False

    #: Marks detectors for the device module, which cannot import this class.
    _is_detector: ClassVar[bool] = True

    #: Whether ``fit_<kind>`` takes its data on any device, because it streams it or computes
    #: in NumPy and the whole set must not be placed on the GPU. ``fit(loader)`` then hands
    #: the set on from the CPU, and the fitted state is moved afterwards.
    _fit_accepts_any_device: ClassVar[bool] = False

    def _require_producer(self) -> Callable[[Tensor], Tensor]:
        """
        The producer (see ``_producer_name``).

        :raises ModelNotSetException: if it is ``None``
        """
        producer = getattr(self, self._producer_name, None)
        if producer is None:
            raise ModelNotSetException
        return producer

    def _call_producer(self, x: Tensor, call: Optional[Callable] = None):
        """
        Send ``x`` to the device of the producer and call it (or ``call``, if the producer is
        not called directly). A device mismatch in the call is explained.
        """
        return _device.call_producer(self, x, call=call)

    def _check_device(
        self,
        *arguments: Tuple[str, object],
        labels: Optional[Tuple[str, object]] = None,
        produced: bool = False,
    ) -> None:
        """
        Raise :class:`DeviceMismatchError` unless the tensors in ``arguments``, pairs
        ``(name, value)``, are on the detector's device, and ``labels`` on theirs. For methods
        that no wrapper checks: ``fit_structured``, and ``predict`` methods that score without
        calling a ``predict_<kind>`` method.

        :param labels: pair ``(name, value)`` of the labels, if any
        :param produced: whether the arguments are the output of the producer
        """
        _device.check_device(
            self,
            list(arguments),
            labels=labels,
            produced_by=self._producer_name if produced else None,
        )

    def _check_fit_device(self, output) -> torch.device:
        """
        The *fit device*: the device of ``output``, what the producer returned for the first
        batch of a fit loader (a tensor, or a list or tuple of tensors).

        :raises DeviceMismatchError: if the detector has a device and it is not the fit device,
            unless the class sets ``_fit_accepts_any_device``. ``fit`` does not move existing
            state.
        """
        fit_device = _device.first_tensor(output).device
        if not self._fit_accepts_any_device:
            _device.check_fit_device(self, fit_device)
        return fit_device

    def _fit_target(self) -> Optional[torch.device]:
        """
        Where a fit that takes its data on any device puts its results: the device of the
        heads, else the device raw inputs are sent to, else ``None``. Such a fit sends the
        blocks it feeds to a head there.
        """
        return _device.fit_target(self)

    def _scoring_device(self, device: Optional[_device.Device]) -> Optional[torch.device]:
        """
        Where a driver (benchmark, GridSearch) sends cached representations: the detector's
        device, else ``device``, else, for a class with a head, the device raw inputs are sent
        to, else ``None`` (they stay on the CPU).
        """
        own = self.device
        if own is not None:
            return own
        if device is not None:
            return torch.device(device)
        if self._head_names:
            # a head whose device cannot be read (a lambda) computes where the model is, so
            # the representations go there, as they would on the raw path
            return _device.producer_device(self)[0]
        # nothing to compute with on a device: scored where the representations are
        return None

    def _components_to(self, device: torch.device) -> None:
        """
        Forward ``device`` to components that place their own data, such as a nearest-neighbor
        search. Called by :meth:`to` and after a fit that takes its data on any device. Does
        nothing by default.
        """

    def _move_fitted(self, device: Optional[torch.device], method: str, the_set) -> None:
        """
        Move the detector's own state and its components to ``device``, if it is given, after
        a fit that takes its data on any device. An out-of-memory error is raised with a hint.
        """
        if device is None:
            return
        try:
            _device.move_own_state(self, device)
            self._components_to(device)
        except torch.cuda.OutOfMemoryError as error:
            raise _device.explain_out_of_memory(
                self, device, the_set, error, method, moving=True
            ) from error

    def _extract(
        self, data_loader: DataLoader, call: Optional[Callable] = None, flatten: bool = True
    ):
        """
        The outputs of the producer for the ID samples of ``data_loader``, collected on the
        CPU, their labels, and the *fit device* (see :meth:`_check_fit_device`).

        :param call: what to call with the inputs, if not the producer itself
        :param flatten: flatten the outputs per sample
        :raises DeviceMismatchError: see :meth:`_check_fit_device`
        """
        from .utils.utils import _id_batches

        zs, ys, fit_device = [], [], None
        with torch.no_grad():
            for x, y in _id_batches(data_loader):
                z = self._call_producer(x, call=call)
                if fit_device is None:
                    fit_device = self._check_fit_device(z)
                zs.append((z.reshape(len(z), -1) if flatten else z).cpu())
                ys.append(y.cpu())
        return torch.cat(zs), torch.cat(ys), fit_device

    def _fit_placed(self, fit: Callable, fit_device: torch.device, *the_set) -> None:
        """
        Place ``the_set`` (tensors, or lists of tensors) on ``fit_device`` and call ``fit``
        with it. An out-of-memory error is raised with a hint on fitting large sets.

        Classes with ``_fit_accepts_any_device`` get the set as it is, and their results are
        moved afterwards to ``_device.fit_target``.
        """
        method = getattr(fit, "__name__", "fit_<kind>")
        if self._fit_accepts_any_device:
            # read before the fit, which may replace the state the target is read from
            target = _device.fit_target(self, fit_device)
            fit(*the_set)
            # a wrapped fit_<kind> has moved its results already; then nothing is left to move
            self._move_fitted(target, method, the_set)
            return
        try:
            fit(*(_device.place(value, fit_device) for value in the_set))
        except torch.cuda.OutOfMemoryError as error:
            raise _device.explain_out_of_memory(
                self, fit_device, the_set, error, method
            ) from error

    def _predict_produced(self, x: Tensor, predict: Callable[[Tensor], Tensor]) -> Tensor:
        """
        Sends ``x`` to the producer, computes its representation under :func:`torch.no_grad`
        and scores it with ``predict``.
        """
        self._require_producer()
        with torch.no_grad():
            z = self._call_producer(x)
        self._check_device((self._producer_name, z), produced=True)
        return predict(z)

    def _fit_produced(
        self, data_loader: DataLoader, fit: Callable[[Tensor, Tensor], Self]
    ) -> Self:
        """
        Extracts the representations of the ID samples in ``data_loader`` with the producer and
        calls ``fit`` on them, on the device the producer returns them on. Does nothing if the
        detector requires no fitting.
        """
        if not self.requires_fit:
            return self
        self._require_producer()
        z, y, fit_device = self._extract(data_loader)
        self._fit_placed(fit, fit_device, z, y)
        return self

    @property
    def device(self) -> Optional[torch.device]:
        """
        The device the detector computes on: the device of the tensors it holds (weights given
        to it, fitted state) and of its head, or ``None`` if it holds neither. It is read from
        them on every access. The model is not part of it.

        :raises DeviceMismatchError: if they are on more than one device
        """
        return _device.single_device(self, _device.sources(self))

    def to(self, device: _device.Device) -> Self:
        """
        Move the detector to ``device``: the tensors and modules it holds, and the model and
        head it was given.

        .. note:: This moves your model in place, as ``model.to(device)`` does. A lambda or
            plain function cannot be moved; a warning says so.

        :param device: target device, e.g. ``"cuda:0"`` or a :class:`torch.device`
        :return: self
        """
        device = torch.device(device)
        _device.move_own_state(self, device)
        _device.move_callables(self, device)
        self._components_to(device)
        return self

    def get_hyperparameters(self) -> Dict:
        """
        Return the detector's current tunable hyperparameter values.

        The default implementation reads, for each key in
        :attr:`hyperparameter_space`, the attribute of the same name. Detectors
        whose hyperparameters are not stored as plain attributes of that name
        should override this together with :meth:`set_hyperparameters`.

        :return: mapping from hyperparameter name to current value
        """
        return {name: getattr(self, name) for name in self.hyperparameter_space}

    def set_hyperparameters(self, **kwargs) -> Self:
        """
        Set tunable hyperparameters by name.

        The default implementation assigns each value to the attribute of the
        same name. Detectors whose hyperparameters require derived state (for
        example a percentile that must be turned into an activation threshold)
        should override this.

        :param kwargs: hyperparameter values to set; keys must be in
            :attr:`hyperparameter_space`
        :return: self
        :raises ValueError: if a key is not a known hyperparameter
        """
        for name, value in kwargs.items():
            if name not in self.hyperparameter_space:
                raise ValueError(
                    f"Unknown hyperparameter '{name}' for {type(self).__name__}. "
                    f"Known hyperparameters: {list(self.hyperparameter_space)}"
                )
            setattr(self, name, value)

        return self

    def __call__(self, *args, **kwargs) -> Tensor:
        """
        Forwards to predict
        """
        return self.predict(*args, **kwargs)

    def fit(self, data_loader: DataLoader) -> Self:
        """
        Fit the detector to a dataset. Some methods require this.

        The base implementation does nothing and returns ``self`` for detectors
        with ``requires_fit = False``. Detectors that require fitting override it. The inputs
        are sent to the device of the model, and the fitted state is created on the device the
        model returns its output on.

        :param data_loader: data loader to fit on. This is usually the training set,
            yielding batches ``(x, y)``.
        :return: the fitted detector
        :raises NotImplementedError: if the detector requires fitting but does not override ``fit()``
        :raises DeviceMismatchError: if the detector holds tensors or a head on another device
            than the output of the model
        """
        if self.requires_fit:
            raise NotImplementedError(
                f"{type(self).__name__} requires fitting and must implement fit()."
            )

        return self

    @abstractmethod
    def predict(self, x: Tensor) -> Tensor:
        """
        Calculates outlier scores. Inputs will be passed through the model.

        :param x: batch of inputs, e.g. images of shape :math:`B \\times C \\times H \\times W`
        :return: outlier scores of shape :math:`B` (:math:`B \\times H \\times W` for grid-like
            input, e.g. in anomaly segmentation). Larger values indicate that the input is more
            likely to be out-of-distribution.

        :raises RequiresFittingException: if detector has to be fitted to some data
        :raises ModelNotSetException: if model was not set
        """
        raise NotImplementedError


class LogitsDetector(Detector):
    """
    Base class for detectors whose alternate public API consumes logits.

    Subclasses implement ``predict_logits(...)`` and optionally ``fit_logits(...)``.
    The default ``predict(x)`` and ``fit(data_loader)`` implementations
    forward raw inputs through ``self.model`` to obtain logits first.
    ``predict_logits`` and ``fit_logits`` raise
    :class:`~pytorch_ood.api.DeviceMismatchError` if their tensor arguments are not on the
    detector's :attr:`device <pytorch_ood.api.Detector.device>`.
    """

    _producer_name = "model"

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _wrap_predict_method(cls, "predict_logits")
        _wrap_fit_method(cls, "fit_logits")

    def predict(self, x: Tensor) -> Tensor:
        """
        Apply the model and forward its logits to ``predict_logits(...)``.

        ``x`` is sent to the device of the model. The model is called as
        is; it is not switched to evaluation mode.

        :param x: input batch, e.g. images of shape :math:`B \\times C \\times H \\times W`
        :return: outlier scores of shape :math:`B` (:math:`B \\times H \\times W` for grid-like
            input)
        :raises ModelNotSetException: if the detector has no model
        """
        return self._predict_produced(x, self.predict_logits)

    def fit(self, data_loader: DataLoader) -> Self:
        """
        Extract logits of the ID samples in a loader with the detector's model and forward them
        to ``fit_logits(...)``. Does nothing if the detector requires no fitting.

        The fitted state is created on the device the model returns its output on.

        :param data_loader: loader yielding batches ``(x, y)``; OOD samples are ignored
        :return: the fitted detector
        :raises ModelNotSetException: if the detector has no model
        :raises ValueError: if the loader contains no ID samples
        :raises DeviceMismatchError: if the detector holds tensors or a head on another device
            than the output of the model
        """
        return self._fit_produced(data_loader, self.fit_logits)

    def fit_logits(self, logits: Tensor, y: Tensor) -> Self:
        """
        Fit the detector directly on logits.

        :param logits: training logits of shape :math:`N \\times C`
        :param y: corresponding class labels of shape :math:`N`
        :return: the fitted detector
        """
        if not self.requires_fit:
            return self
        raise NotImplementedError(
            f"{type(self).__name__} requires fitting but fit_logits() is not implemented"
        )

    def predict_logits(self, logits: Tensor) -> Tensor:
        """
        Calculates outlier scores directly from logits.

        :param logits: logits of shape :math:`B \\times C` (or :math:`B \\times C \\times H \\times W`
            for grid-like input)
        :return: outlier scores of shape :math:`B` (:math:`B \\times H \\times W` for grid-like
            input), larger values indicate that the input is more likely to be out-of-distribution
        """
        raise NotImplementedError


class FeaturesDetector(Detector):
    """
    Base class for detectors whose alternate public API consumes one feature tensor.

    Subclasses implement ``predict_features(...)`` and, when fitting is required,
    ``fit_features(...)``. The default ``predict(x)`` and ``fit(data_loader)`` implementations
    forward raw inputs through ``self.encoder`` to obtain features first.
    ``predict_features`` and ``fit_features`` raise
    :class:`~pytorch_ood.api.DeviceMismatchError` if their tensor arguments are not on the
    detector's :attr:`device <pytorch_ood.api.Detector.device>`.

    **Parameter naming convention**: Subclasses that accept a feature extractor should use
    the parameter name ``encoder`` to receive a callable that produces pooled feature vectors
    of shape :math:`B \\times D`, where :math:`B` is batch size and :math:`D` is feature dimension.
    """

    _producer_name = "encoder"

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _wrap_predict_method(cls, "predict_features")
        _wrap_fit_method(cls, "fit_features")

    def predict(self, x: Tensor) -> Tensor:
        """
        Apply the encoder and forward its features to ``predict_features(...)``.

        ``x`` is sent to the device of the encoder. The encoder is called as
        is; it is not switched to evaluation mode.

        :param x: input batch, e.g. images of shape :math:`B \\times C \\times H \\times W`
        :return: outlier scores of shape :math:`B`
        :raises ModelNotSetException: if the detector has no encoder
        :raises RequiresFittingException: if the detector requires fitting and was not fitted
        """
        return self._predict_produced(x, self.predict_features)

    def fit(self, data_loader: DataLoader) -> Self:
        """
        Extract features of the ID samples in a loader with the detector's encoder and forward
        them to ``fit_features(...)``. Does nothing if the detector requires no fitting.

        The fitted state is created on the device the encoder returns its output on.

        :param data_loader: loader yielding batches ``(x, y)``; OOD samples are ignored
        :return: the fitted detector
        :raises ModelNotSetException: if the detector has no encoder
        :raises ValueError: if the loader contains no ID samples
        :raises DeviceMismatchError: if the detector holds tensors or a head on another device
            than the output of the encoder
        """
        return self._fit_produced(data_loader, self.fit_features)

    def fit_features(self, x: Tensor, y: Tensor) -> Self:
        """
        Fit the detector directly on feature tensors.

        :param x: training features of shape :math:`N \\times D`
        :param y: corresponding class labels of shape :math:`N`
        :return: the fitted detector
        """
        if not self.requires_fit:
            return self
        raise NotImplementedError(
            f"{type(self).__name__} requires fitting but fit_features() is not implemented"
        )

    def predict_features(self, x: Tensor) -> Tensor:
        """
        Calculate outlier scores directly from feature tensors.

        :param x: pooled features of shape :math:`B \\times D`
        :return: outlier scores of shape :math:`B`, larger values indicate that the input is more
            likely to be out-of-distribution
        """
        raise NotImplementedError


class FeatureMapsDetector(Detector):
    """
    Base class for detectors whose alternate public API consumes feature maps.

    Subclasses implement ``predict_feature_maps(...)`` and, when fitting is
    required, ``fit_feature_maps(...)`` and ``fit(data_loader)``. The default ``predict(x)``
    forwards raw inputs through ``self.backbone`` to obtain feature maps first; there is no
    default ``fit(data_loader)``. ``predict_feature_maps`` and ``fit_feature_maps`` raise
    :class:`~pytorch_ood.api.DeviceMismatchError` if their tensor arguments are not on the
    detector's :attr:`device <pytorch_ood.api.Detector.device>`.

    **Parameter naming convention**: Subclasses that accept a feature extractor should use
    the parameter name ``backbone`` to receive a callable that produces spatial feature maps
    of shape :math:`B \\times C \\times H \\times W`, where :math:`B` is batch size, :math:`C` is number of
    channels, and :math:`H, W` are spatial dimensions.
    """

    _producer_name = "backbone"
    # no default fit: extract_features flattens each sample, which would lose the C x H x W shape
    # that fit_feature_maps needs

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _wrap_predict_method(cls, "predict_feature_maps")
        _wrap_fit_method(cls, "fit_feature_maps")

    def predict(self, x: Tensor) -> Tensor:
        """
        Apply the backbone and forward its feature maps to ``predict_feature_maps(...)``.

        ``x`` is sent to the device of the backbone. The backbone is called as
        is; it is not switched to evaluation mode.

        :param x: input batch, e.g. images of shape :math:`B \\times C \\times H \\times W`
        :return: outlier scores of shape :math:`B`
        :raises ModelNotSetException: if the detector has no backbone
        :raises RequiresFittingException: if the detector requires fitting and was not fitted
        """
        return self._predict_produced(x, self.predict_feature_maps)

    def fit_feature_maps(self, feature_maps: Tensor, y: Tensor) -> Self:
        """
        Fit the detector directly on feature maps.

        :param feature_maps: training feature maps of shape :math:`N \\times C \\times H \\times W`
        :param y: corresponding class labels of shape :math:`N`
        :return: the fitted detector
        """
        if not self.requires_fit:
            return self
        raise NotImplementedError(
            f"{type(self).__name__} requires fitting but fit_feature_maps() is not implemented"
        )

    def predict_feature_maps(self, feature_maps: Tensor) -> Tensor:
        """
        Calculates outlier scores directly from feature maps.

        :param feature_maps: feature maps of shape :math:`B \\times C \\times H \\times W`
        :return: outlier scores of shape :math:`B`, larger values indicate that the input is more
            likely to be out-of-distribution
        """
        raise NotImplementedError


class StructuredDetector(Detector):
    """
    Base class for detectors whose alternate public API consumes structured inputs.

    This is used for detectors whose non-model interface is not well described
    by a single tensor family, for example lists of per-layer features or mixed
    inputs such as logits plus feature maps. ``predict_structured`` and ``fit_structured``
    raise :class:`~pytorch_ood.api.DeviceMismatchError` if their tensor arguments are not on the
    detector's :attr:`device <pytorch_ood.api.Detector.device>`.
    """

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _wrap_predict_method(cls, "predict_structured")
        # fit_structured has no fixed signature: only the detector knows which argument holds
        # the labels, so it drops the OOD rows itself (see _id_rows_for_fit)

    def fit_structured(self, *args, **kwargs) -> Self:
        """
        Fit the detector directly on structured intermediate representations.

        The expected arguments depend on the detector, see its documentation.

        :return: the fitted detector
        """
        if not self.requires_fit:
            return self
        raise NotImplementedError(
            f"{type(self).__name__} requires fitting but fit_structured() is not implemented"
        )

    def predict_structured(self, *args, **kwargs) -> Tensor:
        """
        Calculates outlier scores directly from structured intermediate representations.

        The expected arguments depend on the detector, see its documentation.

        :return: outlier scores with one entry per input, larger values indicate that the input is
            more likely to be out-of-distribution
        """
        raise NotImplementedError


class GradientDetector(Detector):
    """
    Base class for detectors that require gradient computation during prediction.

    Unlike feature- or logit-based detectors that operate under ``torch.no_grad()``,
    these detectors compute gradients (input-space, parameter-space, or
    activation-space) as part of the scoring process. Callers must ensure that
    the model and inputs are in a state that allows gradient computation.
    """

    pass
