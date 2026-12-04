"""

..  autoclass:: pytorch_ood.utils.GridSearch
    :members:

"""

import logging
import math
from contextlib import contextmanager
from itertools import product
from typing import Dict, Iterator, List, Optional

import torch
from torch import Tensor
from torch.utils.data import DataLoader

from .. import _device
from .._device import Device
from ..api import Detector, FeaturesDetector, GradientDetector, LogitsDetector
from .utils import _extract_outputs

__all__ = ["GridSearch"]

log = logging.getLogger(__name__)


@contextmanager
def _out_of_memory_hint(
    detector: Detector, method: str, device: torch.device, *the_set: Tensor
) -> Iterator[None]:
    """Re-raise an out-of-memory error with a hint on fitting large sets, as ``fit`` does."""
    try:
        yield
    except torch.cuda.OutOfMemoryError as error:
        raise _device.explain_out_of_memory(detector, device, the_set, error, method) from error


class GridSearch:
    """
    Grid search over a detector's hyperparameters, replicating the automatic
    parameter search (APS) protocol used by OpenOOD: every combination in the
    search space is evaluated on a held-out validation set, and the combination
    that optimizes the target metric is selected.

    The validation loader must contain both in-distribution (label ``>= 0``) and
    out-of-distribution (label ``< 0``) samples.

    For detectors that expose pooled features (``encoder``) or logits (``model``),
    the model outputs are extracted **once** and reused across all candidates, so
    each candidate only re-runs the cheap fit/score step on cached tensors. For
    other detectors (e.g. gradient-based), the full forward pass is repeated per
    candidate.

    .. note::
        This **mutates the detector**: on return it is fitted (if required) and
        configured with the best hyperparameters. For detectors evaluated via the
        non-cached path (e.g. those operating on raw inputs), put the underlying
        model in ``eval()`` mode so that dropout/batch-norm noise does not confound
        the comparison across candidates. For segmentation, pass a segmentation metric.

    .. code-block:: python

        detector = ASH(backbone=..., head=...)  # ASH does not require fitting
        search = GridSearch(detector, fit_loader=None, val_loader=val_loader)
        best = search.run()             # also leaves `detector` set to the best params
        print(best, search.best_score_)

    :param detector: detector to tune; must define a non-empty ``hyperparameter_space``
        unless one is passed explicitly
    :param fit_loader: data used to (re-)fit the detector per candidate. Only used if the
        detector requires fitting; otherwise pass ``None`` (the argument itself is not optional).
    :param val_loader: validation data containing both ID and OOD samples
    :param hyperparameter_space: overrides the detector's ``hyperparameter_space``
    :param metric: a metric from :mod:`pytorch_ood.metrics`, or any object with
        ``update(scores=..., labels=...)``, ``compute() -> dict`` and ``reset()``. Defaults to
        :class:`pytorch_ood.metrics.OODMetrics`.
    :param metric_name: key to read from the metric's ``compute()`` dict. Default ``"AUROC"``.
    :param higher_is_better: whether the metric should be maximized. Default ``True``.
    :param device: device to move the detector and its model to with
        :meth:`Detector.to() <pytorch_ood.api.Detector.to>` before the search. By default, the
        detector stays where it is: inputs are sent to its model, and it is fitted on the
        device its model returns its outputs on.
    :raises ValueError: if the search space is empty (or contains a hyperparameter without
        candidate values)
    """

    def __init__(
        self,
        detector: Detector,
        fit_loader: Optional[DataLoader],
        val_loader: DataLoader,
        hyperparameter_space: Optional[Dict[str, List]] = None,
        metric=None,
        metric_name: str = "AUROC",
        higher_is_better: bool = True,
        device: Optional[Device] = None,
    ):
        self.detector = detector
        self.fit_loader = fit_loader
        self.val_loader = val_loader
        self.space = hyperparameter_space or detector.hyperparameter_space
        if not self.space:
            raise ValueError(
                f"{type(detector).__name__} has an empty hyperparameter_space; "
                "nothing to search. Pass hyperparameter_space explicitly."
            )
        for name, values in self.space.items():
            if not values:
                raise ValueError(f"Search space for hyperparameter '{name}' is empty.")
        if metric is None:
            # imported here: pytorch_ood.metrics imports from pytorch_ood.utils
            from ..metrics import OODMetrics

            metric = OODMetrics()
        self.metric = metric
        self.metric_name = metric_name
        self.higher_is_better = higher_is_better
        self.device = device

        self.best_params_: Optional[Dict] = None  #: best hyperparameters found
        self.best_score_: Optional[float] = None  #: best validation score
        self.results_: List[Dict] = []  #: per-candidate ``{params, score}`` records

    def _candidates(self):
        names = list(self.space.keys())
        for values in product(*(self.space[name] for name in names)):
            yield dict(zip(names, values))

    def _read_metric(self) -> float:
        result = self.metric.compute()
        if self.metric_name not in result:
            raise ValueError(
                f"metric_name '{self.metric_name}' is not produced by the metric; "
                f"available metrics: {sorted(result)}"
            )
        return float(result[self.metric_name])

    def _score(self, scores: Tensor, y: Tensor) -> float:
        self.metric.reset()
        self.metric.update(scores=scores, labels=y)
        return self._read_metric()

    def run(self) -> Dict:
        """
        Run the grid search.

        The detector's ``hyperparameter_space`` is overwritten with the resolved search space.
        The attributes ``best_params_``, ``best_score_`` and ``results_`` are not reset when
        ``run()`` is called again, so create a new :class:`GridSearch` for a fresh search.

        :return: the best hyperparameter combination. As a side effect, ``detector``
            is left fitted (if required) and configured with these values.
        :raises ValueError: if a detector that requires fitting is given no
            ``fit_loader``, or if no candidate produced a finite score.
        """
        if self.device is not None:
            self.detector.to(self.device)

        # Make the resolved search space authoritative so set_hyperparameters accepts its
        # keys, whether the space came from the detector or the override argument.
        self.detector.hyperparameter_space = self.space

        if self.detector.requires_fit and self.fit_loader is None:
            raise ValueError("fit_loader is required to tune a detector that requires fitting")

        # Decide whether model outputs can be extracted once and cached.
        cached_features = (
            isinstance(self.detector, FeaturesDetector)
            and not isinstance(self.detector, GradientDetector)
            and getattr(self.detector, "encoder", None) is not None
        )
        cached_logits = (
            isinstance(self.detector, LogitsDetector)
            and getattr(self.detector, "model", None) is not None
        )

        # The model outputs are extracted once and placed, with their labels, on the device the
        # model returns them on, like in fit(loader). A detector whose state or head is elsewhere
        # raises in fit_<kind> or predict_<kind>; nothing is moved for it.
        z_train = y_train = z_val = y_val = None
        if cached_features or cached_logits:
            name = "encoder" if cached_features else "model"
            producer = getattr(self.detector, name)
            cls = type(self.detector).__name__
            if self.detector.requires_fit:
                z, y, device = _extract_outputs(
                    self.fit_loader, producer, name, cls, False, self.device
                )
                method = self._fit_method(cached_features)
                with _out_of_memory_hint(self.detector, method, device, z, y):
                    z_train, y_train = z.to(device), y.to(device)
            z, y, device = _extract_outputs(
                self.val_loader, producer, name, cls, True, self.device
            )
            z_val, y_val = z.to(device), y.to(device)

        self.results_ = []
        for params in self._candidates():
            self.detector.set_hyperparameters(**params)
            self._fit(cached_features, cached_logits, z_train, y_train)
            score = self._predict_score(cached_features, cached_logits, z_val, y_val)
            self.results_.append({"params": params, "score": score})

            # never select a non-finite score (e.g. NaN from a degenerate candidate)
            if not math.isfinite(score):
                continue

            if (
                self.best_score_ is None
                or (self.higher_is_better and score > self.best_score_)
                or (not self.higher_is_better and score < self.best_score_)
            ):
                self.best_score_ = score
                self.best_params_ = params

        if self.best_params_ is None:
            raise ValueError(
                "No hyperparameter combination produced a finite score; cannot select a best."
            )

        # Leave the detector consistently configured AND fitted for the best params
        # (the last candidate evaluated is generally not the best one).
        self.detector.set_hyperparameters(**self.best_params_)
        self._fit(cached_features, cached_logits, z_train, y_train)
        return self.best_params_

    @staticmethod
    def _fit_method(cached_features: bool) -> str:
        return "fit_features" if cached_features else "fit_logits"

    def _fit(self, cached_features, cached_logits, z_train, y_train) -> None:
        detector = self.detector
        if not detector.requires_fit:
            return
        if cached_features or cached_logits:
            method = self._fit_method(cached_features)
            with _out_of_memory_hint(detector, method, z_train.device, z_train, y_train):
                getattr(detector, method)(z_train, y_train)
        else:
            detector.fit(self.fit_loader)

    def _predict_score(self, cached_features, cached_logits, z_val, y_val) -> float:
        """:param z_val: the cached validation set, on the device the model returned it on"""
        if cached_features:
            return self._score_or_nan(self.detector.predict_features(z_val), y_val)

        if cached_logits:
            return self._score_or_nan(self.detector.predict_logits(z_val), y_val)

        # Fallback: no caching possible, run the full pipeline per candidate.
        self.metric.reset()
        for x, y in self.val_loader:
            if self.device is not None:
                # detectors of the library send inputs to their model themselves; a detector
                # that just calls its model relies on this
                x = x.to(self.device)
            scores = self.detector.predict(x)
            # Non-finite scores must not be scored: custom metrics may map them to a
            # spurious perfect value.
            if not torch.isfinite(scores).all():
                return float("nan")
            self.metric.update(scores=scores, labels=y.to(scores.device))
        return self._read_metric()

    def _score_or_nan(self, scores: Tensor, y: Tensor) -> float:
        if not torch.isfinite(scores).all():
            return float("nan")
        return self._score(scores, y)
