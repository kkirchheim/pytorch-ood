"""

..  autoclass:: pytorch_ood.detector.MultiMahalanobis
    :members:
    :inherited-members:
    :show-inheritance:
"""

import logging
import warnings
from typing import List, Optional, Union

import torch
from torch import Tensor
from torch.nn import Module
from torch.utils.data import DataLoader
from typing_extensions import Self

from ..api import (
    DetectorInfo,
    ModelNotSetException,
    Paper,
    RequiresFittingException,
    StructuredDetector,
    Task,
)
from ..utils.utils import _fit_gaussian, _id_batches, _id_rows_for_fit, _squared_mahalanobis

log = logging.getLogger(__name__)


class MultiMahalanobis(StructuredDetector):
    """
    Implements the Mahalanobis Method from the paper *A Simple Unified Framework for Detecting
    Out-of-Distribution Samples and Adversarial Attacks* which supports several layers.

    For each of the given :math:`i` layers, the method calculates a class center :math:`\\mu_{iy}` for each class,
    and a shared covariance matrix :math:`\\Sigma_i` from the data.
    The per-layer outlier score is half the squared Mahalanobis distance to the closest class center:

    .. math :: M_i(x) = \\frac{1}{2} \\min_k (f_i(x) - \\mu_{ik})^{\\top} \\Sigma_i^{-1} (f_i(x) - \\mu_{ik})

    The paper uses the negated distance as a confidence score, so the sign is flipped.

    Here, :math:`f_i(x)` is the spatial mean of the output of the first :math:`i` layers.
    The final outlier score is the sum of all per-layer scores, :math:`\\sum_i \\alpha_i M_i(x)`,
    where :math:`\\alpha_i` is ``alpha[i]``.

    :math:`\\Sigma_i` is the shared within-class covariance (centered outer products divided by the
    number of samples), regularized or pseudo-inverted as in
    :class:`~pytorch_ood.detector.Mahalanobis`.

    .. note ::
        This does not yet support ODIN preprocessing. Also, the :math:`\\alpha` values have to be determined manually.

    .. rubric:: Examples

    See the :doc:`gallery example </auto_examples/detectors/mmahalanobis>`.
    """

    info = DetectorInfo(
        paper=Paper(
            title="A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks",
            venue="NeurIPS",
            year=2018,
            url="https://arxiv.org/abs/1807.03888",
            code="https://github.com/pokaxpoka/deep_Mahalanobis_detector",
        ),
        tasks={Task.CLASSIFICATION},
    )

    requires_fit = True
    _producer_name = "model"

    def __init__(
        self,
        model: List[Module],
        alpha: Optional[List[float]] = None,
        eps: float = 1e-10,
        use_pinv: bool = False,
    ):
        """
        :param model: list of consecutive neural network layers :math:`f_1(\\cdot),...,f_n(\\cdot)`;
            layer :math:`i` is evaluated on the output of all previous layers.
        :param alpha: weighting of the individual layers. Defaults to uniform weighting.
        :param eps: regularization constant added to the diagonal of each covariance matrix before
            inversion, so that the matrix is invertible. Not used if ``use_pinv`` is ``True``.
        :param use_pinv: if ``True``, use the pseudo-inverse of each unregularized covariance
            instead of the inverse of the regularized one, ignoring directions without variance.
        """
        super(MultiMahalanobis, self).__init__()

        if len(model) == 0:
            raise ValueError("No modules given")

        self.model = model
        self.eps = eps
        self.use_pinv = use_pinv

        # parameters of Gaussians
        #: Centers (set by fit; assigning it has no effect)
        self.mu: List[Tensor] = []
        #: Covariance Matrices (set by fit; assigning it has no effect)
        self.cov: List[Tensor] = []
        #: Precision Matrices (set by fit; assigning it has no effect)
        self.precision: List[Tensor] = []
        # per layer: factor L of the precision (P = L L^T) and mu @ L, used for scoring
        self._whitening: List[Tensor] = []
        self._whitened_mu: List[Tensor] = []

        if alpha is None:
            # uniform weighting by default if alpha is not given
            alpha = [1.0] * len(model)

        self.alpha = alpha  #: Per-layer weighting factors

    def _pooled_features(self, x: Tensor) -> List[Tensor]:
        """The spatial means of the outputs of the layers, each layer applied to the previous."""
        zs = []
        for layer in self.model:
            x = layer(x)
            zs.append(x.mean(dim=(2, 3)).reshape(x.shape[0], -1))
        return zs

    def fit(self, data_loader: DataLoader) -> Self:
        """
        Fit one gaussian to the features of each layer. Will average over feature maps. The
        Gaussians are created on the device of the output of ``model``.

        :param data_loader: dataset to fit on.
        :return: self
        :raises ValueError: if the regularized covariance is not positive definite (e.g. ``eps=0``)
        :raises ModelNotSetException: if ``model`` is empty
        :raises DeviceMismatchError: if the detector holds Gaussians on another device than the
            output of ``model``
        """
        if not self.model:
            raise ModelNotSetException

        zs: List[List[Tensor]] = [[] for _ in self.model]
        ys: List[Tensor] = []
        fit_device = None
        with torch.no_grad():
            for x, y in _id_batches(data_loader):
                pooled = self._call_producer(x, call=self._pooled_features)
                if fit_device is None:
                    fit_device = self._check_fit_device(pooled)
                for buffer, z in zip(zs, pooled):
                    buffer.append(z.cpu())
                ys.append(y.cpu())

        log.debug(f"Extracted features of {len(self.model)} layers.")
        # the chunks are freed once concatenated, so that the data is not held twice
        per_layer = [torch.cat(z) for z in zs]
        labels = torch.cat(ys)
        del zs, ys
        self._fit_placed(self.fit_structured, fit_device, per_layer, labels)
        return self

    def fit_structured(self, zs: List[Tensor], y: Tensor) -> Self:
        """
        Fit parameters of the multivariate Gaussians, on the device of ``zs``.

        :param zs: list with one tensor per layer, each of shape :math:`N \\times D_i`, all on the
            detector's device if it has one
        :param y: class labels of shape :math:`N` on the device of ``zs``, must contain all
            classes :math:`0, ..., K-1`; OOD samples (labels below zero) are ignored with a warning
        :return: self
        :raises ValueError: if the regularized covariance is not positive definite (e.g. ``eps=0``)
            or if there is no ID sample
        :raises DeviceMismatchError: if ``zs`` is not on the detector's device or ``y`` not on the
            device of ``zs``
        """
        self._check_device(("zs", zs), labels=("y", y))
        zs, y = _id_rows_for_fit(zs, y)

        classes = y.unique()

        # we assume here that all class 0 >= labels <= classes.max() exist
        assert len(classes) == classes.max().item() + 1

        n_classes = len(classes)

        # computed into locals and assigned at the end, so that a refit replaces the parameters
        gaussians = []
        for layer_idx, z in enumerate(zs):
            log.debug(
                f"Calculating mahalanobis parameters for layer {layer_idx} with {n_classes=} {z.shape=} {y.shape=}"
            )
            gaussians.append(
                _fit_gaussian(z, y, n_classes=n_classes, eps=self.eps, use_pinv=self.use_pinv)
            )

        self.mu = [g.mu for g in gaussians]
        self.cov = [g.cov for g in gaussians]
        self.precision = [g.precision for g in gaussians]
        self._whitening = [g.whitening for g in gaussians]
        self._whitened_mu = [g.whitened_mu for g in gaussians]
        return self

    def _calc_gaussian_scores(self, z: Tensor, layer_idx) -> Tensor:
        """ """
        features = z.reshape(z.size(0), z.size(1), -1)
        features = torch.mean(features, 2).to(self.mu[layer_idx].dtype)
        # the factor -0.5 (Gaussian log-density term) is taken from the reference implementation
        return -0.5 * _squared_mahalanobis(
            features, self._whitening[layer_idx], self._whitened_mu[layer_idx]
        )

    @torch.no_grad()
    def predict_structured(
        self, zs: List[Tensor], device: Optional[Union[str, torch.device]] = None
    ) -> Tensor:
        """
        Calculates the weighted sum of the per-layer Mahalanobis scores directly on features.

        :param zs: per-layer features, each of shape :math:`B \\times D_i` or
            :math:`B \\times C_i \\times H \\times W`, on the detector's device
        :param device: deprecated and ignored. The features have to be on the device of the
            detector.
        :return: outlier scores of shape :math:`B`
        :raises RequiresFittingException: if the detector was not fitted
        """
        if device is not None:
            warnings.warn(
                "MultiMahalanobis.predict_structured(device=...) has no effect and will be "
                "removed: pass the features on the device of the detector.",
                DeprecationWarning,
                stacklevel=3,  # called through the wrapper that checks devices
            )
        # scoring needs the whitening computed by fit: mu/precision set by hand do not suffice, and
        # objects pickled before it existed lack the attribute
        if not getattr(self, "_whitening", None):
            raise RequiresFittingException

        batch_size = zs[0].shape[0]

        scores = torch.empty(batch_size, len(zs), device=zs[0].device)

        for layer_idx, z in enumerate(zs):
            md_k = self._calc_gaussian_scores(z, layer_idx)

            score = -torch.max(md_k, dim=1).values
            scores[:, layer_idx] = self.alpha[layer_idx] * score

        return scores.sum(dim=1)

    def predict(self, x: Tensor) -> Tensor:
        """
        :param x: input batch of shape :math:`B \\times C \\times H \\times W`, sent to the
            device of ``model``. Every layer must output 4-dimensional feature maps.
        :return: outlier scores of shape :math:`B`
        :raises ModelNotSetException: if ``model`` is empty
        :raises RequiresFittingException: if the detector was not fitted
        """
        if not self.model:
            raise ModelNotSetException

        if not getattr(self, "_whitening", None):
            raise RequiresFittingException

        with torch.no_grad():
            zs = self._call_producer(x, call=self._pooled_features)
        self._check_device(("model", zs), produced=True)
        return self.predict_structured(zs)

    @property
    def n_classes(self):
        """
        Number of classes the model is fitted for
        """
        if not self.mu:
            raise RequiresFittingException

        return self.mu[0].shape[0]
