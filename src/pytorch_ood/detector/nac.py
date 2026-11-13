"""

..  autoclass:: pytorch_ood.detector.NACUE
    :members:
    :inherited-members:
    :show-inheritance:
    :exclude-members:
"""

import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Iterator, List, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor
from torch.nn import Module
from torch.utils.data import DataLoader

from pytorch_ood.api import (
    DetectorInfo,
    GradientDetector,
    ModelNotSetException,
    Paper,
    RequiresFittingException,
    Task,
)

from ..utils.utils import _id_batches


def _default_feature_reduce(z: Tensor) -> Tensor:
    """
    Reduce a layer output `z` to a 2D tensor (B, N).
    - If z is already (B, N): leave as is.
    - If z is (B, C, H, W): average over spatial dims => (B, C)
    - Otherwise: flatten all but batch => (B, -1)
    """
    if z.ndim == 2:
        return z
    if z.ndim == 4:
        return z.mean(dim=(2, 3))
    return z.flatten(start_dim=1)


def _bin_indices(z_hat: Tensor, m: int) -> Tensor:
    """
    Map z_hat in [0,1] to integer bins in {0,...,m-1}.
    """
    z_hat = torch.clamp(z_hat, 0.0, 1.0)
    # edge case: z_hat == 1.0 -> m, clamp to m-1
    idx = torch.floor(z_hat * m).to(torch.long)
    return torch.clamp(idx, 0, m - 1)


def _bin_indices_logit(z_hat: torch.Tensor, m: int, U: float = 10.0) -> torch.Tensor:
    eps = 1e-6
    z = z_hat.clamp(eps, 1 - eps)
    u = torch.log(z) - torch.log1p(-z)  # logit
    u = u.clamp(-U, U)
    t = (u + U) / (2 * U)  # in [0,1]
    idx = (t * m).floor().clamp(0, m - 1).long()
    return idx


def _bin_indices_geometric(z_hat: torch.Tensor, m: int, eps: float = 1e-6) -> torch.Tensor:
    # symmetric geometric bins on (0, 1): dense near 0 and 1
    z = z_hat.clamp(eps, 1 - eps)

    m1 = m // 2
    m2 = m - m1

    # edges for [eps, 0.5]
    left = torch.logspace(
        torch.log10(torch.tensor(eps, device=z.device)),
        torch.log10(torch.tensor(0.5, device=z.device)),
        steps=m1 + 1,
        device=z.device,
    )
    # edges for (0.5, 1-eps] mirrored
    right = 1.0 - left.flip(0)

    # combine (avoid duplicating 0.5)
    edges = torch.cat([left, right[1:]], dim=0)  # length m+1

    # bucketize gives indices in [0, m]
    idx = torch.bucketize(z, edges, right=False) - 1
    return idx.clamp(0, m - 1).long()


@dataclass
class _LayerStats:
    m: int
    o_star: int
    counts: Tensor  # (N, M) int64


class NACUE(GradientDetector):
    """
    Neuron Activation Coverage from the paper *Neuron Activation Coverage: Rethinking Out-of-Distribution Detection and Generalization*

    For each of the given layers, the detector computes :math:`z \\cdot \\partial \\mathrm{KL} / \\partial z` for every neuron,
    where the KL divergence is taken between the softmax output and the uniform distribution.
    This value is squashed with a sigmoid of steepness :math:`\\alpha` and assigned to one of :math:`M` bins per neuron.
    The bins are geometric, i.e., dense near 0 and 1.
    :meth:`fit <pytorch_ood.detector.NACUE.fit>` counts how often each bin is hit on ID data.
    A sample is scored by its coverage :math:`\\phi = \\min(\\text{count} / O^*, 1)`, averaged over neurons and
    summed over layers. The negative coverage is returned, so larger scores indicate outliers.

    Both fitting and prediction need gradients and run forward and backward passes of the model.
    The model is used in the mode it is given, so you should usually call ``model.eval()`` first.

    .. rubric:: Examples

    .. code-block:: python

        detector = NACUE(model, layers=[model.layer3, model.layer4])
        detector.fit(train_loader)
        scores = detector(x)
    """

    info = DetectorInfo(
        paper=Paper(
            title="Neuron Activation Coverage: Rethinking Out-of-distribution Detection and Generalization",
            venue="ICLR",
            year=2024,
            url="https://arxiv.org/pdf/2306.02879",
            code=None,
        ),
        tasks={Task.CLASSIFICATION},
        ai_coded=True,
    )

    requires_fit = True
    _producer_name = "model"

    def __init__(
        self,
        model: Optional[Module],
        layers: Sequence[Module],
        m_bins: Union[int, Sequence[int]] = 50,
        alpha: Union[float, Sequence[float]] = 100.0,
        o_star: Union[int, Sequence[int]] = 50,
        feature_reduce: Optional[Callable[[Tensor], Tensor]] = None,
        device: Optional[Union[str, torch.device]] = None,
    ):
        """
        :param model: A classifier that returns logits of shape :math:`B \\times C`, where :math:`B` denotes the batch size and
                      :math:`C` the number of classes. ``None`` raises a
                      :class:`~pytorch_ood.api.ModelNotSetException` in ``fit`` and ``predict``.
        :param layers: Sequence of modules whose outputs :math:`z` are used to compute NAC. For a ResNet-style architecture, e.g.
                      ``[model.layer1, model.layer2, model.layer3, model.layer4]``.
        :param m_bins: Number of histogram bins :math:`M` per neuron (geometrically spaced). Either a single value (shared across all layers) or one value per layer.
        :param alpha: Sigmoid steepness parameter :math:`\\alpha`. Either a single value (shared across all layers) or one value
                      per layer.
        :param o_star: Bin-filling parameter :math:`O^*` (minimum count required for full coverage). Either a single value
                       (shared across all layers) or one value per layer.
        :param feature_reduce: Function mapping a layer output tensor to a 2D tensor of shape :math:`B \\times N`, where :math:`B`
                              denotes the batch size and :math:`N` the number of neurons. Defaults to: identity for tensors of
                              shape :math:`B \\times N`, spatial mean for tensors of shape :math:`B \\times C \\times H \\times W`, otherwise flatten.
        :param device: Deprecated and ignored, the device of ``model`` is used. Will be removed.
        """
        if device is not None:
            warnings.warn(
                "NACUE(device=...) has no effect, the device of the model is used, and the argument "
                "will be removed.",
                DeprecationWarning,
                stacklevel=2,
            )
        self.model = model
        self.layers = list(layers)
        self.feature_reduce = feature_reduce or _default_feature_reduce

        def _expand(v, cast):
            if isinstance(v, (list, tuple)):
                if len(v) != len(self.layers):
                    raise ValueError(
                        "If you pass per-layer hyperparameters, length must match `layers`."
                    )
                return [cast(x) for x in v]
            return [cast(v) for _ in self.layers]

        self.m_bins = _expand(m_bins, int)
        self.alpha = _expand(alpha, float)
        self.o_star = _expand(o_star, int)

        self._fitted: bool = False
        self._stats: List[_LayerStats] = []

    # ----------------------------- pytorch-ood API -----------------------------

    def fit(self, data_loader: DataLoader) -> "NACUE":
        """
        Collect the activation histograms of all neurons. Inputs are sent to the device of
        ``model``; the histograms are kept on the CPU.

        :param data_loader: loader with ID samples; batches may be tensors or ``(x, y)`` tuples.
            In tuples, OOD samples (labels :math:`< 0`) are ignored. Gradients are required, so the
            call must not be wrapped in ``torch.no_grad``.
        :return: self
        :raises ValueError: if the loader contains no ID samples
        """
        if self.model is None:
            raise ModelNotSetException("NACUE requires a model.")
        with self._observing_layers() as captured:
            return self._fit(data_loader, captured)

    def _fit(self, data_loader: DataLoader, captured: List[Tensor]) -> "NACUE":
        self._fitted = False

        def id_inputs():
            # batches may be plain tensors, without labels
            batches = (
                (b[0], b[1]) if isinstance(b, (tuple, list)) else (b, None) for b in data_loader
            )
            for x, _ in _id_batches(batches):
                # the activations need a graph even if the model's parameters are frozen
                yield x.detach().requires_grad_(True)

        # First pass: initialize histograms (need N per layer)
        self._stats = []
        with torch.enable_grad():
            for x in id_inputs():
                captured.clear()
                logits = self._call_producer(x)
                _ = logits.sum()

                if not self._stats:
                    for li, z in enumerate(captured):
                        z2 = self.feature_reduce(z)
                        n = z2.shape[1]
                        counts = torch.zeros((n, self.m_bins[li]), dtype=torch.long, device="cpu")
                        self._stats.append(
                            _LayerStats(m=self.m_bins[li], o_star=self.o_star[li], counts=counts)
                        )
                break

        # Second pass: accumulate histograms
        for x in id_inputs():
            with torch.enable_grad():
                captured.clear()
                logits = self._call_producer(x)
                p = torch.softmax(logits, dim=1)
                dkl = -(torch.log(p + 1e-12)).mean(dim=1)
                loss = dkl.sum()

                grads = torch.autograd.grad(
                    loss,
                    captured,  # list of tensors
                    retain_graph=False,
                    create_graph=False,
                    allow_unused=False,
                )

                for li, (z, grad) in enumerate(zip(captured, grads)):
                    # grad = torch.autograd.grad(loss, z, retain_graph=True, create_graph=False)[0]
                    prod = z * grad
                    p2 = self.feature_reduce(prod)  # (B, N)
                    z_hat = torch.sigmoid(self.alpha[li] * p2)

                    m = self._stats[li].m
                    idx = _bin_indices_geometric(z_hat.detach(), m=m)
                    n = idx.shape[1]

                    neuron_offsets = (
                        torch.arange(n, device=idx.device, dtype=torch.long) * m
                    ).view(1, n)
                    index_flat = (neuron_offsets + idx).flatten()

                    ones = torch.ones_like(index_flat, dtype=torch.long)
                    counts_flat = self._stats[li].counts.view(-1)
                    # the histograms stay on the CPU (to be reworked)
                    counts_flat.scatter_add_(0, index_flat.to("cpu"), ones.to("cpu"))

        self._fitted = True
        return self

    def predict(self, x: Tensor) -> Tensor:
        """
        Compute outlier scores.

        :param x: input batch of shape :math:`B \\times C \\times H \\times W`, sent to the device
            of ``model``. Gradients are required, so the call must not be wrapped in
            ``torch.no_grad``.
        :return: outlier scores of shape :math:`B`
        """
        if self.model is None:
            raise ModelNotSetException("NACUE requires a model.")
        if not self._fitted:
            raise RequiresFittingException("Call `fit` before `predict`.")
        with self._observing_layers() as captured:
            return self._predict(x, captured)

    def _predict(self, x: Tensor, captured: List[Tensor]) -> Tensor:
        # the activations need a graph even if the model's parameters are frozen
        x = x.detach().requires_grad_(True)

        with torch.enable_grad():
            logits = self._call_producer(x)
            p = torch.softmax(logits, dim=1)
            dkl = -(torch.log(p + 1e-12)).mean(dim=1)  # (B,)
            loss = dkl.sum()

            layer_scores: List[Tensor] = []
            for li, z in enumerate(captured):
                grad = torch.autograd.grad(loss, z, retain_graph=True, create_graph=False)[0]
                prod = z * grad
                p2 = self.feature_reduce(prod)  # (B, N)
                z_hat = torch.sigmoid(self.alpha[li] * p2)

                m = self._stats[li].m
                idx = _bin_indices_geometric(z_hat.detach(), m=m)  # (B, N)

                # the histograms are on the CPU (to be reworked)
                counts = self._stats[li].counts.to(idx.device)  # (N, M)
                # gather counts for each (sample, neuron)
                # idx_T: (N, B) to gather along dim=1
                idx_t = idx.transpose(0, 1)  # (N, B)
                o = counts.gather(dim=1, index=idx_t).transpose(0, 1).to(torch.float32)  # (B, N)

                phi = torch.clamp(o / float(self._stats[li].o_star), max=1.0)  # (B, N)
                s = phi.mean(dim=1)  # (B,)
                layer_scores.append(s)

            id_likeness = torch.stack(layer_scores, dim=0).sum(dim=0)  # (B,)
            outlier_score = -id_likeness  # pytorch-ood convention: larger => more outlier
        return outlier_score.detach()

    # ----------------------------- internals -----------------------------

    @contextmanager
    def _observing_layers(self) -> Iterator[List[Tensor]]:
        """
        Yields a list that collects the outputs of the layers while the block runs, and removes the
        hooks afterwards.
        """
        captured: List[Tensor] = []

        def hook(_module: Module, _inp: Tuple[Tensor, ...], out: Tensor) -> None:
            # keep tensor in computation graph (no detach)
            captured.append(out)

        handles = [layer.register_forward_hook(hook) for layer in self.layers]
        try:
            yield captured
        finally:
            for handle in handles:
                handle.remove()
