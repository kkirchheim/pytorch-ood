General Information
**************************


Terminology & Scope
-----------------------------------------

Out-of-Distribution Detection, Anomaly Detection, Novelty Detection,
Open-Set Recognition, and other related tasks share similarities in their
objectives and methodologies.
However, different researchers may use different terminologies, and there is,
to our knowledge, currently no clear consensus on the nomenclature.
Consequently, some of the terms may be used interchangeably.

The survey paper `Generalized Out-of-Distribution Detection: A Survey <https://arxiv.org/abs/2110.11334>`__
presents a possible nomenclature.

PyTorch-OOD aims to provide well-tested implementations of methods for Out-of-Distribution Detection.
However, it may also cover approaches from closely related fields,
such as Anomaly Detection or Novelty Detection.

Experimental Workflow
=========================

OOD Detection Experiments usually involve the following steps:


1. Training a Deep Neural Network.
2. Creating an OOD detector, which is optionally fitted on some training data.
3. Evaluating the OOD detector on some benchmark dataset.


.. _design-choices:

Design Choices
-----------------

Our goal is to provide a flexible and adaptable solution that can be easily
integrated into the entire workflow, enabling users
to test and compare various methods in a standardized and reproducible manner.

While PyTorch-OOD aims to be as general as possible, there are certain assumptions that we have to make.
These are as follows:


1) OOD Detection is Binary Classification
==========================================

PyTorch-OOD approaches Out-of-Distribution (OOD) detection as a binary
classification task with the objective of distinguishing between
in-distribution (ID) and out-of-distribution (OOD) data.
This binary classification is performed in addition to other tasks,
such as classification or segmentation.

2) Detectors predict Outlier Scores
===================================
PyTorch-OOD assumes that each OOD detector produces outlier scores,
which are numerical values that indicate the degree of outlierness of a
given sample, i.e., higher scores mean that the sample is more likely OOD.

While this assumption may not be applicable to some methods, we believe that most
methods can be modified to produce outlier scores. For example, the
:class:`OpenMax <pytorch_ood.detector.OpenMax>` detector is exposed through this interface
by using the probability of the unknown class as outlier score.


3) OOD Points have Negative Labels
===================================

PyTorch-OOD follows a labeling convention in which in-distribution data
samples (also called *known* data) are assigned target class labels greater
than or equal to zero (:math:`>= 0`). Out-of-distribution
data samples (also called *unknown* data), whether available during training or not, are
assigned target values less than zero (:math:`< 0`).


.. _devices:

Devices
========================
A detector computes on one device: the device of the tensors it holds, such as weights you
passed or statistics it fitted, and of the ``head`` you gave it.
:attr:`detector.device <pytorch_ood.api.Detector.device>` reads it from them.

- Raw inputs are sent to your model, so ``detector(x)`` and ``detector.fit(loader)`` work
  with inputs on the CPU and a model on the GPU. This needs a model whose device can be read:
  a module, a method of a module, or a :func:`functools.partial` of those. Inputs for a lambda
  or plain function are sent to the device of the detector if it has one, and otherwise stay
  where they are.
- ``fit(loader)`` creates the state of the detector where your model returns its output. If
  the detector already holds tensors or a head on another device, it raises a
  :class:`~pytorch_ood.api.DeviceMismatchError` instead of moving them; call
  :meth:`detector.to(device) <pytorch_ood.api.Detector.to>` first. This also happens for a
  detector that was built before you moved the model, if it stores a copy of weights or of
  the head (:class:`~pytorch_ood.detector.ViM`, :class:`~pytorch_ood.detector.Residual`,
  :class:`~pytorch_ood.detector.DICE`, :class:`~pytorch_ood.detector.NCI`).
- Features or logits that you pass to ``predict_features``, ``fit_features`` and the like are
  not moved for you. If they are on another device than the detector, a
  :class:`~pytorch_ood.api.DeviceMismatchError` names both devices and how to fix it. Labels
  have to be on the device of the features. A head that is a lambda or plain function cannot
  be checked beforehand; the error is then raised when its call fails. The same error is
  raised by ``detector(x)`` when
  you moved the model after fitting. Four detectors take the data for ``fit_features`` or
  ``fit_feature_maps`` on any device, because they would otherwise need the whole set on the
  GPU, and place what they fitted where their head or model is:
  :class:`~pytorch_ood.detector.KNN`, :class:`~pytorch_ood.detector.NNGuide`,
  :class:`~pytorch_ood.detector.ReAct` and :class:`~pytorch_ood.detector.VRA`. Their
  ``fit(loader)`` does not raise either when the detector is elsewhere.
- :meth:`detector.to(device) <pytorch_ood.api.Detector.to>` moves the detector, together with
  the model and head you gave it, in place. Use it when you moved your model after building or
  fitting the detector: tensors that a detector copied from your model, or fitted, do not
  follow the model on their own. A lambda or plain function cannot be moved; a warning says so.
- :meth:`Benchmark.evaluate <pytorch_ood.benchmark.Benchmark.evaluate>` and
  :class:`~pytorch_ood.utils.GridSearch` leave detectors and models where they are, unless you
  pass ``device``.

A detector that holds no tensors and no head, such as
:class:`~pytorch_ood.detector.MaxSoftmax`, has no device and scores what it gets where it is;
``detector.to(device)`` then only moves its model.
A nearest-neighbor search (:class:`~pytorch_ood.detector.KNN`,
:class:`~pytorch_ood.detector.NNGuide`) keeps its reference set with the search: after fitting,
a search without a device has it where the model is, and
:meth:`detector.to(device) <pytorch_ood.api.Detector.to>` moves it. A search created with
``TorchNearestNeighbors(device="cpu")`` keeps it on the CPU. The search accepts queries from
any device, so features for :class:`~pytorch_ood.detector.KNN` may be anywhere; features for
:class:`~pytorch_ood.detector.NNGuide` have to be on the device of its head.

A detector is fitted on the device of its model. If the fit set does not fit in GPU memory:

- For :class:`~pytorch_ood.detector.KNN` and :class:`~pytorch_ood.detector.NNGuide`, pin the
  search to the CPU with ``search=TorchNearestNeighbors(device="cpu")``; ``fit(loader)`` then
  never places the set on the GPU.
- A detector that holds nothing before it is fitted, such as
  :class:`~pytorch_ood.detector.Mahalanobis`, can be fitted on the CPU: extract the features,
  call ``fit_features`` with them on the CPU, and move the detector afterwards with
  :meth:`detector.to(device) <pytorch_ood.api.Detector.to>`.
- A detector that holds weights or a head has to be on the CPU for this as well, since
  ``fit_features`` raises for features on another device. Build it from weights on the CPU,
  or call ``detector.to("cpu")`` first, which also moves your model.
