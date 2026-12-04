# Adapted from https://github.com/VectorInstitute/gram-ood-detection
"""

..  autoclass:: pytorch_ood.detector.Gram
    :members:
    :inherited-members:
    :show-inheritance:
"""

import logging
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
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
from ..utils.utils import _id_batches

log = logging.getLogger(__name__)


class Gram(StructuredDetector):
    """
    Implements the Gram-matrix-based method from the paper *Detecting Out-of-Distribution Examples with
    In-distribution Examples and Gram Matrices*.

    The Gram detector identifies OOD examples by analyzing feature correlations within the layers of a neural network using Gram matrices,
    which are computed as:

    .. math:: G^p_l = \\left(F_l^p F_l^{p \\top}\\right)^{\\frac{1}{p}}

    Where :math:`F_l` is the feature-map in layer :math:`l` (the output of ``feature_layers[l]``) and :math:`p`
    is a pole (an entry of ``num_poles_list``).
    The Gram matrices capture the pairwise correlations between feature maps, which can be seen as capturing the image style.
    For each layer, matrices for several values of :math:`p`, called *poles* are computed.
    During fitting, class-specific minimum and maximum bounds are calculated for each entry of the
    (row-summed) Gram matrices of the ID data in multiple layers of the neural network.
    For a test input :math:`x`, deviations :math:`\\delta_l(x)` are calculated layer-wise by comparing each Gram
    matrix entry against the stored bounds of the predicted class.
    The total deviation is the sum over all layers :math:`l`, normalized by the expected deviation of the layer,
    which is estimated on a held-out fraction of the fitting data:

    .. math:: \\Delta(x) = \\sum_{l} \\frac{\\delta_l(x)}{\\mathbb{E}[\\delta_l]}

    Higher values indicate more likely OOD inputs.
    """

    info = DetectorInfo(
        paper=Paper(
            title="Detecting Out-of-Distribution Examples with Gram Matrices",
            venue="ICML",
            year=2020,
            url="https://arxiv.org/abs/1912.12510",
            code="https://github.com/VectorInstitute/gram-ood-detection",
        ),
        tasks={Task.CLASSIFICATION},
    )

    requires_fit = True
    _producer_name = "feature_layers"
    _head_names = ("head",)

    #: fraction of the fitting data (per class) held out to estimate the expected deviation
    validation_fraction = 0.1

    def __init__(
        self,
        head: Module,
        feature_layers: List[Module],
        num_classes: int,
        num_poles_list: Optional[List[int]] = None,
    ):
        """
        :param head: the head of the model. It receives the output of the last of the ``feature_layers`` and has
            to return logits of shape :math:`B \\times C`.
        :param feature_layers: the layers of the model to be used for feature extraction, applied sequentially
            (each layer consumes the output of the previous one). Their outputs are the feature maps :math:`F_l`.
        :param num_classes: the number of classes :math:`C` in the dataset, must match the size of the logits
        :param num_poles_list: the list of poles :math:`p` to be used for higher-order Gram matrices.
            Default is :math:`1, \\ldots, L`, where :math:`L` is the number of layers.
        """
        super(Gram, self).__init__()
        self.head = head
        self.feature_layers = feature_layers
        self.num_layer = len(feature_layers)
        self.num_classes = num_classes
        if num_poles_list is None:
            self.num_poles_list = range(1, len(self.feature_layers) + 1)
        else:
            self.num_poles_list = num_poles_list

        #: per-entry lower bounds, indexed ``[layer][pole]``, each of shape :math:`\\text{num\\_classes} \\times C_l`
        self.feature_min: Optional[List[List[Tensor]]] = None
        #: per-entry upper bounds, indexed ``[layer][pole]``, each of shape :math:`\\text{num\\_classes} \\times C_l`
        self.feature_max: Optional[List[List[Tensor]]] = None
        #: expected deviation :math:`\mathbb{E}[\delta_l]` per layer, shape :math:`L`
        self.layer_norm: Optional[Tensor] = None

    @torch.no_grad()
    def _create_feature_list(self, data: Tensor) -> Tuple[Tensor, List[Tensor]]:
        """
        :param data: input tensor
        :return: logits and features for each layer
        """
        feature_list = []
        for idx in range(self.num_layer):
            data = self.feature_layers[idx](data)
            feature_list.append(data.clone())

        logits = self.head(data)

        assert logits.shape[1] == self.num_classes, (
            f"You set num_classes={self.num_classes} but got {logits.shape[1]}"
        )

        return logits, feature_list

    @staticmethod
    def _gram_vector(feature: Tensor, p: int) -> Tensor:
        """
        Row sums of the :math:`p`-th order Gram matrix of a batch of feature maps.

        :param feature: feature maps of shape :math:`B \\times C \\times ...`
        :return: gram statistics of shape :math:`B \\times C`
        """
        temp = feature.detach() ** p
        temp = temp.reshape(temp.shape[0], temp.shape[1], -1)
        temp = torch.matmul(temp, temp.transpose(dim0=2, dim1=1)).sum(dim=2)
        return (temp.sign() * torch.abs(temp) ** (1 / p)).reshape(temp.shape[0], -1)

    @staticmethod
    def _deviation(g: Tensor, mins: Tensor, maxs: Tensor) -> Tensor:
        """
        Elementwise out-of-bounds deviation, summed over gram entries.

        :param g: gram statistics of shape :math:`B \\times C`
        :param mins: lower bounds, broadcastable to :math:`B \\times C`
        :param maxs: upper bounds, broadcastable to :math:`B \\times C`
        :return: deviations of shape :math:`B`
        """
        dev = (F.relu(mins - g) / torch.abs(mins + 1e-6)).sum(dim=1)
        dev = dev + (F.relu(g - maxs) / torch.abs(maxs + 1e-6)).sum(dim=1)
        return dev

    def fit(self, data_loader: DataLoader) -> Self:
        """
        Calculate the per-entry minimum and maximum bounds of the Gram matrix statistics of
        the training data, as well as the expected deviation per layer. Ignores OOD inputs.

        :param data_loader: data loader for training data
        :return: self
        :raises ModelNotSetException: if ``head`` is ``None``
        :raises ValueError: if a class between ``0`` and ``num_classes - 1`` has no in-distribution samples

        The held-out split is random but drawn with a fixed seed, so fitting again on the same data
        gives the same detector. If a class has fewer than 10 samples, no data is held out for it.
        The statistics are collected on the CPU and placed on the device of the logits.
        """
        if self.head is None:
            raise ModelNotSetException

        num_poles = len(self.num_poles_list)

        # collected[class][layer][pole] -> list of (B_i, C_l) gram statistics
        collected = [
            [[[] for _ in range(num_poles)] for _ in range(self.num_layer)]
            for _ in range(self.num_classes)
        ]

        fit_device = None
        with torch.no_grad():
            for n, (x, y) in enumerate(_id_batches(data_loader)):
                logits, feature_list = self._call_producer(x, call=self._create_feature_list)
                if fit_device is None:
                    fit_device = self._check_fit_device(logits)
                # the statistics are collected on the CPU, so the labels that index them, too
                y = y.cpu()

                for layer_idx in range(self.num_layer):
                    for pole_idx, p in enumerate(self.num_poles_list):
                        g = self._gram_vector(feature_list[layer_idx], p).cpu()
                        for clazz in y.unique():
                            c = int(clazz.item())
                            collected[c][layer_idx][pole_idx].append(g[y == clazz])

                if n % 100 == 0:
                    log.debug(f"Fitting: {n}/{len(data_loader)}")

        # hold out a fraction of each class to estimate the expected deviation per layer
        # a fixed seed: refitting must not depend on the global random state (fit is idempotent)
        generator = torch.Generator().manual_seed(0)
        splits = {}
        for c in range(self.num_classes):
            if not collected[c][0][0]:
                raise ValueError(f"No ID samples for class {c}")
            n_c = sum(t.shape[0] for t in collected[c][0][0])
            perm = torch.randperm(n_c, generator=generator)
            n_val = int(self.validation_fraction * n_c)
            splits[c] = (perm[n_val:], perm[:n_val])

        feature_min = [[None] * num_poles for _ in range(self.num_layer)]
        feature_max = [[None] * num_poles for _ in range(self.num_layer)]
        val_deviations = [[] for _ in range(self.num_layer)]

        for layer_idx in range(self.num_layer):
            for pole_idx in range(num_poles):
                cls_min, cls_max = [], []
                for c in range(self.num_classes):
                    g = torch.cat(collected[c][layer_idx][pole_idx])
                    trn, _ = splits[c]
                    cls_min.append(g[trn].min(dim=0).values)
                    cls_max.append(g[trn].max(dim=0).values)
                feature_min[layer_idx][pole_idx] = torch.stack(cls_min)
                feature_max[layer_idx][pole_idx] = torch.stack(cls_max)

            for c in range(self.num_classes):
                trn, val = splits[c]
                if len(val) == 0:
                    continue
                dev = torch.zeros(len(val))
                for pole_idx in range(num_poles):
                    g_val = torch.cat(collected[c][layer_idx][pole_idx])[val]
                    dev += self._deviation(
                        g_val,
                        feature_min[layer_idx][pole_idx][c],
                        feature_max[layer_idx][pole_idx][c],
                    )
                val_deviations[layer_idx].append(dev)

        norms = []
        for layer_idx in range(self.num_layer):
            expected = torch.tensor(1.0)
            if val_deviations[layer_idx]:
                mean_dev = torch.cat(val_deviations[layer_idx]).mean()
                if mean_dev > 0:
                    expected = mean_dev
            norms.append(expected)

        # reduced on the CPU; the results go to the device the detector computes on
        self.feature_min = [[t.to(fit_device) for t in poles] for poles in feature_min]
        self.feature_max = [[t.to(fit_device) for t in poles] for poles in feature_max]
        self.layer_norm = torch.stack(norms).to(fit_device)
        return self

    def predict(self, x: Tensor) -> Tensor:
        """
        Calculate deviation for inputs

        :param x: input tensor, sent to the device of the first of the ``feature_layers`` and
            passed through them and ``head``
        :return: Gram based deviations of shape :math:`B`
        :raises ModelNotSetException: if ``head`` is ``None``
        :raises RequiresFittingException: if the detector was not fitted
        """
        if self.head is None:
            raise ModelNotSetException

        if self.feature_min is None:
            raise RequiresFittingException

        logits, feature_list = self._call_producer(x, call=self._create_feature_list)
        self._check_device(
            ("the features from `feature_layers`", feature_list), ("the logits", logits)
        )
        return self._score(logits, feature_list)

    def predict_structured(self, logits: Tensor, feature_list: List[Tensor]) -> Tensor:
        """
        :param logits: logits given by your model, shape :math:`B \\times C`, on the detector's
            device
        :param feature_list: list of features extracted from the model, one tensor of shape
            :math:`B \\times C_l \\times \\ldots` for each entry of ``feature_layers``, in the same
            order, on the detector's device
        :return: Gram based deviations of shape :math:`B`
        :raises RequiresFittingException: if the detector was not fitted
        """
        return self._score(logits, feature_list)

    @torch.no_grad()
    def _score(self, logits: Tensor, feature_list: List[Tensor]) -> Tensor:
        """
        Calculate deviation for inputs

        :param logits: logits of input
        :param feature_list: list of features extracted from the model

        :return: Gram based deviations
        """
        if self.feature_min is None or self.feature_max is None:
            raise RequiresFittingException("Fit the detector first.")

        device = logits.device
        predictions = torch.argmax(logits, dim=1)
        deviations = torch.zeros(size=(logits.shape[0],), device=device)

        for layer_idx in range(self.num_layer):
            layer_dev = torch.zeros(size=(logits.shape[0],), device=device)
            for pole_idx, p in enumerate(self.num_poles_list):
                g = self._gram_vector(feature_list[layer_idx], p)
                mins = self.feature_min[layer_idx][pole_idx][predictions]
                maxs = self.feature_max[layer_idx][pole_idx][predictions]
                layer_dev += self._deviation(g, mins, maxs)

            deviations += layer_dev / self.layer_norm[layer_idx]

        return deviations
