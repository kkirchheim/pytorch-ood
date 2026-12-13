Benchmarks
==========

Benchmark objects aim to provide a higher level interface to recreate the
OOD detection benchmarks used in the literature. All of them implement the common
:doc:`benchmark interface </core_api/benchmarks>`. Examples can be found
:doc:`in the benchmark examples <auto_examples/benchmarks/index>`.

.. py:module:: pytorch_ood.benchmark


ODIN
----------

.. toctree::
   :maxdepth: 1

   CIFAR-10 <benchmarks/cifar10_odin>
   CIFAR-100 <benchmarks/cifar100_odin>


OpenOOD
----------

.. toctree::
   :maxdepth: 1

   CIFAR-10 <benchmarks/cifar10_openood>
   CIFAR-100 <benchmarks/cifar100_openood>
   ImageNet <benchmarks/imagenet_openood>
   ImageNet-200 <benchmarks/imagenet200_openood>


SSB (Semantic Split Benchmark)
------------------------------

SSB divides fine-grained visual datasets (birds, cars, aircraft) into known and unknown classes,
with unknown classes further split by semantic similarity: **Easy** OOD classes are visually dissimilar
from known classes, while **Hard** OOD classes are visually similar. This enables evaluation of OOD
detection methods on both straightforward and challenging cases.

.. toctree::
   :maxdepth: 1

   CUB-200 <benchmarks/cub_ssb>
   Stanford Cars <benchmarks/stanfordcars_ssb>
   FGVC Aircraft <benchmarks/aircraft_ssb>


OpenMIBOOD
----------

The benchmarks proposed in
*OpenMIBOOD: Open Medical Imaging Benchmarks for Out-Of-Distribution Detection*
(`arXiv:2503.16247 <https://arxiv.org/abs/2503.16247>`_, CVPR 2025).
Each benchmark uses a 4-way split (ID, covariate-shifted ID, near-OOD, far-OOD).
With ``download=True``, the publicly available datasets are downloaded automatically. The others
require registration, and some need preprocessing with the scripts from the
`OpenMIBOOD repository <https://github.com/remic-othr/OpenMIBOOD>`_. The documentation of each
benchmark lists which datasets are affected and explains how to prepare them.

.. image:: https://raw.githubusercontent.com/remic-othr/OpenMIBOOD/main/Datasets_Summary.jpg
   :alt: OpenMIBOOD datasets overview

.. toctree::
   :maxdepth: 1

   MIDOG (microscopy / mitosis) <benchmarks/midog_openmibood>
   PhaKIR (surgical video) <benchmarks/phakir_openmibood>
   OASIS-3 (brain MRI) <benchmarks/oasis3_openmibood>


TrustworthyAI
-------------

Text classification benchmarks proposed in
*Classical Out-of-Distribution Detection Methods Benchmark in Text Classification Tasks*
(`ACL SRW 2023 <https://aclanthology.org/2023.acl-srw.20>`_).
With News Category as ID data, the OOD data ranges from similar headlines to texts in other languages. In the others,
three datasets take turns as ID data, with either different topics (20 Newsgroups) or the same task on data
from different sources (SST-2, IMDB and Yelp).

The data is downloaded from the `repository of the authors <https://github.com/mateuszbaransanok/TrustworthyAI>`_,
which contains the random splits used in the paper. This requires ``gdown``.

The ``transform`` receives a :class:`str`. For :meth:`evaluate <pytorch_ood.benchmark.Benchmark.evaluate>`, it has
to return a tensor of fixed length, for example token indices with padding.

.. toctree::
   :maxdepth: 1

   News Category <benchmarks/newscategory_trustworthyai>
   20 Newsgroups Computer <benchmarks/computer_trustworthyai>
   20 Newsgroups Politics <benchmarks/politics_trustworthyai>
   20 Newsgroups Sports <benchmarks/sports_trustworthyai>
   SST-2 <benchmarks/sst2_trustworthyai>
   IMDB <benchmarks/imdb_trustworthyai>
   Yelp Polarity <benchmarks/yelp_trustworthyai>
