"""

..  autoclass:: pytorch_ood.detector.SCALE
    :members:
    :inherited-members:
    :show-inheritance:
    :exclude-members: fit
"""

import logging
from typing import Callable, Optional

import numpy as np
import torch.nn
from torch import Tensor

from ..api import DetectorInfo, FeatureMapsDetector, Paper, Task
from ..utils.utils import _check_fraction
from .energy import EnergyBased

log = logging.getLogger(__name__)


def scale(x: Tensor, percentile: float = 0.65) -> Tensor:
    """
    Computes the SCALE per-sample scaling factor and applies it to the
    (unpruned) activations.

    The scaling factor is :math:`\\exp(s_1 / s_2)`, where :math:`s_1` is the sum
    over all activations and :math:`s_2` is the sum over the top-``(1 - percentile)``
    activations. Unlike ASH-S, the activations are **not** pruned: the top-k
    selection is used only to derive the scaling factor, which is then applied
    to the original, full activation tensor.

    :param x: feature maps of shape :math:`B \\times C \\times H \\times W`
    :param percentile: fraction in :math:`[0, 1]` of activations to consider as pruned when
        computing the scaling factor. Values close to ``1`` leave few activations for
        :math:`s_2`; ``1.0`` itself is degenerate (empty top-k, infinite factor).
    :return: scaled feature maps, same shape as ``x``
    """
    assert x.dim() == 4
    assert 0.0 <= percentile <= 1.0

    b, c, h, w = x.shape

    # sum over all activations per sample
    s1 = x.sum(dim=[1, 2, 3])

    n = x.shape[1:].numel()
    k = n - int(np.round(n * percentile))
    # reshape instead of view, since the feature maps may be non-contiguous (e.g. channels_last)
    t = x.reshape(b, c * h * w)
    v, i = torch.topk(t, k, dim=1)

    # sum over the surviving (top-k) activations per sample
    s2 = v.sum(dim=1)

    # an all-zero sample has s1 = s2 = 0; dividing by 1 gives ratio 0, i.e. a factor of exp(0) = 1
    empty = (s1 == 0) & (s2 == 0)
    scale = s1 / s2.masked_fill(empty, 1)
    return x * torch.exp(scale[:, None, None, None])


class SCALE(FeatureMapsDetector):
    """
    Implements SCALE from the paper
    *Scaling for Training Time and Post-hoc Out-of-distribution Detection Enhancement*.

    SCALE scales the activations in some layer of the network (backbone) by a
    per-sample factor and propagates the result through the remainder (head) of
    the network. The resulting logits are then mapped to outlier scores by ``detector``, by default
    :meth:`EnergyBased.score <pytorch_ood.detector.EnergyBased.score>`. The feature maps have to be 4-dimensional.

    The scaling factor :math:`\\exp(s_1 / s_2)` is derived from the ratio between the
    sum over all activations (:math:`s_1`) and the sum over the largest
    ``(1 - percentile)`` fraction of activations (:math:`s_2`). In contrast to
    :class:`ASH <pytorch_ood.detector.ASH>` (ASH-S), the activations themselves are
    **not pruned**: the paper finds that activation pruning is detrimental to
    OOD detection, while scaling the *full* activations enhances it.

    The paper applies SCALE after the last average pooling layer.

    .. note::
        If :math:`s_1 = s_2 = 0` (for example an all-zero feature map), the paper's ratio
        :math:`s_1 / s_2` is undefined. This implementation deviates and takes the ratio as
        :math:`0`, so that the map is multiplied by :math:`\\exp(0) = 1`.

    .. rubric:: Examples

    .. code-block:: python

        model = WideResNet()
        detector = SCALE(
            backbone = model.feature_maps,
            head = model.forward_feature_maps,
            detector = EnergyBased.score
        )
        scores = detector(images)
    """

    info = DetectorInfo(
        paper=Paper(
            title="Scaling for Training Time and Post-hoc Out-of-distribution Detection Enhancement",
            venue="ICLR",
            year=2024,
            url="https://arxiv.org/abs/2310.00227",
            code="https://github.com/kai422/SCALE",
        ),
        tasks={Task.CLASSIFICATION},
        ai_coded=True,
    )

    _head_names = ("head",)

    #: Default search space for :class:`pytorch_ood.utils.GridSearch`, with fractions in :math:`[0, 1]`.
    # This matches the percentile sweep used by OpenOOD.
    hyperparameter_space = {
        "percentile": [0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95],
    }

    def __init__(
        self,
        backbone: Callable[[Tensor], Tensor],
        head: Callable[[Tensor], Tensor],
        percentile: float = 0.65,
        detector: Optional[Callable[[Tensor], Tensor]] = None,
    ):
        """
        :param backbone: first part of model to use, should output feature maps of shape
            :math:`B \\times C \\times H \\times W`
        :param head: second part of model used after applying scaling, should output logits
        :param percentile: fraction in :math:`[0, 1]` of activations treated as pruned when computing the
            scaling factor
        :param detector: callable that maps logits of shape :math:`B \\times C` to outlier scores of
            shape :math:`B`. Defaults to :meth:`EnergyBased.score <pytorch_ood.detector.EnergyBased.score>`.
        """
        self.backbone = backbone
        self.head = head
        self.percentile = _check_fraction("percentile", percentile)
        self.detector = detector or EnergyBased.score

    @torch.no_grad()
    def predict_feature_maps(self, feature_maps: Tensor) -> Tensor:
        """
        Scales the feature maps and scores the resulting logits.

        :param feature_maps: feature maps of shape :math:`B \\times C \\times H \\times W`
        :return: outlier scores of shape :math:`B`
        """
        x = scale(feature_maps, self.percentile)
        x = self.head(x)
        return self.detector(x)
