"""

..  autoclass:: pytorch_ood.detector.WeightedEBO
    :members:
    :inherited-members:
    :show-inheritance:
    :exclude-members: fit, fit_logits
"""

from typing import Optional

import torch
from torch import Tensor

from ..api import DetectorInfo, LogitsDetector, Paper, Task


class WeightedEBO(LogitsDetector):
    """
    Implements the Weighted Energy Based Score of  *VOS: Learning what you don’t know by virtual outlier synthesis*.

    This method calculates the energy from the weighted logits. The energy :math:`E(x)` is returned as outlier score.
    The weights can be obtained, for example, by training with the :class:`pytorch_ood.loss.VOSRegLoss`.

    Overall, the score is defined as:

    .. math::
        E(x) = - \\log{\\sum_i w_{i} e^{f_i(x)}}

    where :math:`f_i(x)` indicates the :math:`i^{th}` logit value predicted by :math:`f` and :math:`w_i` indicates the weight of class :math:`i`, i.e. the ReLU of the given ``weights``.

    .. rubric:: Examples

    .. code-block:: python

        # on the device of the model
        weights = torch.nn.Linear(num_classes, 1).weight.to(device)
        detector = WeightedEBO(model, weights)
        scores = detector(images)
    """

    info = DetectorInfo(
        paper=Paper(
            title="VOS: Learning What You Don't Know by Virtual Outlier Synthesis",
            venue="ICLR",
            year=2022,
            url="https://arxiv.org/pdf/2202.01197.pdf",
            code="https://github.com/deeplearning-wisc/vos/",
        ),
        tasks={Task.CLASSIFICATION, Task.SEGMENTATION},
    )

    def __init__(self, model: Optional[torch.nn.Module], weights: torch.Tensor):
        """
        :param model: neural network :math:`f` to use, is assumed to output logits. Can be
            ``None`` when using ``predict_logits(...)`` directly.
        :param weights: tensor of shape :math:`C` or :math:`1 \\times C`, where :math:`C` is the number of classes
            (e.g. ``Linear(C, 1).weight``), on the device of the logits. Negative entries are
            clipped to 0. A copy is stored.
        """
        super(WeightedEBO, self).__init__()

        self.model = model
        self.weights = weights.detach().clone()

    def predict_logits(self, logits: Tensor) -> Tensor:
        """
        :param logits: logits of shape :math:`B \\times C` (or :math:`B \\times C \\times H \\times W`)
        :return: outlier scores of shape :math:`B` (or :math:`B \\times H \\times W`)
        """
        return self.score(logits, self.weights)

    @staticmethod
    def score(logits: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """
        Weighted energy of the logits, see :class:`WeightedEBO <pytorch_ood.detector.WeightedEBO>`.

        :param logits: logits of shape :math:`B \\times C` (or :math:`B \\times C \\times H \\times W`)
        :param weights: tensor with the class weights, of shape :math:`C` or :math:`1 \\times C`
        :return: energy of shape :math:`B` (or :math:`B \\times H \\times W`)
        :raise ValueError: if ``logits`` is neither 2-dimensional nor 4-dimensional
        """
        if logits.ndim not in (2, 4):
            raise ValueError(f"Unsupported input shape: {logits.shape}")

        weights = weights.relu().reshape(1, -1, *[1] * (logits.ndim - 2))
        # in log space, since exp overflows float32 for logits above 88
        return -torch.logsumexp(logits + weights.log(), dim=1)
