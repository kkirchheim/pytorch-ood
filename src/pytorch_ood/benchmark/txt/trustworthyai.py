"""
Benchmarks from "Classical Out-of-Distribution Detection Methods Benchmark in Text Classification Tasks"
"""

from functools import partial
from typing import Callable, ClassVar, List, Tuple

from torch.utils.data import Dataset

from pytorch_ood.api import BenchmarkInfo, Paper, Task
from pytorch_ood.benchmark import Benchmark
from pytorch_ood.dataset.txt import (
    LanguageDetection,
    NewsCategory,
    NewsGroup20Raw,
    TwitterTopic,
    YelpPolarity,
)
from pytorch_ood.dataset.txt.trustworthyai import _IMDBResplit, _SST2Resplit
from pytorch_ood.utils import ToUnknown

_INFO = BenchmarkInfo(
    paper=Paper(
        title="Classical Out-of-Distribution Detection Methods Benchmark in Text Classification Tasks",
        venue="ACL SRW",
        year=2023,
        url="https://aclanthology.org/2023.acl-srw.20",
        code="https://github.com/mateuszbaransanok/TrustworthyAI",
    ),
    tasks={Task.CLASSIFICATION},
    ai_coded=True,
)

_SST2 = ("SST2", _SST2Resplit)
_IMDB = ("IMDB", _IMDBResplit)
_YELP = ("YelpPolarity", partial(YelpPolarity, subset="small"))
_COMPUTER = ("Computer", partial(NewsGroup20Raw, subset="computer"))
_POLITICS = ("Politics", partial(NewsGroup20Raw, subset="politics"))
_SPORTS = ("Sports", partial(NewsGroup20Raw, subset="sports"))


class _TrustworthyAI(Benchmark):
    """
    Shared base of the benchmarks, which only differ in their datasets.
    """

    #: creates the ID dataset for a ``split``
    _dataset_in: ClassVar[Callable[..., Dataset]]
    #: name and constructor of each OOD dataset, of which the test split is used
    _datasets_out: ClassVar[List[Tuple[str, Callable[..., Dataset]]]]

    def __init__(self, root: str, transform: Callable, download: bool = False) -> None:
        """
        :param root: where to store datasets
        :param transform: transform to apply to the texts, has to return a tensor for :meth:`evaluate`
        :param download: if ``True``, download the datasets if not already present (requires ``gdown``)
        :raises RuntimeError: if a dataset is not found in ``root``, or corrupted
        """
        self.transform = transform
        kwargs = {"transform": transform, "download": download}

        dataset_in = type(self)._dataset_in
        self.train_in = dataset_in(root, split="train", **kwargs)
        self.val_in = dataset_in(root, split="val", **kwargs)
        self.test_in = dataset_in(root, split="test", **kwargs)
        self.test_oods = [
            dataset(root, split="test", target_transform=ToUnknown(), **kwargs)
            for _, dataset in self._datasets_out
        ]

        self.ood_names: List[str] = [name for name, _ in self._datasets_out]  #: OOD Dataset names

    def train_set(self) -> Dataset:
        """
        In-distribution training dataset. The authors fit DICE, KNN and ViM on it.
        """
        return self.train_in

    def val_set(self) -> Dataset:
        """
        In-distribution validation dataset. The authors fit KL-Matching and ReAct on it.
        """
        return self.val_in

    def test_sets(self, known=True, unknown=True) -> List[Dataset]:
        """
        List of the different test datasets.

        :param known: include ID
        :param unknown: include OOD
        :return: with ``known`` and ``unknown``, one dataset per entry of ``ood_names`` that
            combines the ID test set with that OOD set. With ``unknown`` only, the OOD sets in the
            order of ``ood_names``. With ``known`` only, the ID test set, once.
        :raises ValueError: if both ``known`` and ``unknown`` are false
        """
        if known and unknown:
            return [self.test_in + other for other in self.test_oods]

        if known and not unknown:
            return [self.test_in]

        if not known and unknown:
            return self.test_oods

        raise ValueError("At least one of `known` or `unknown` must be True")


class NewsCategory_TrustworthyAI(_TrustworthyAI):
    """
    Replicates the benchmark for News Category, in which the similarity of the OOD data to the ID data varies.

    ID data are the seven largest classes of News Category. Outlier datasets are, with their names in ``ood_names``:

    * Near-OOD: the other ten classes of News Category (``NewsCategoryOOD``) and tweets (``TwitterTopic``)
    * Far-OOD: reviews (``SST2``, ``IMDB``, ``YelpPolarity``)
    * Distinct-OOD: texts in other languages (``LanguageDetection``)
    * News Category with shuffled words, for the ID classes (``NewsCategoryShuffledID``) and the OOD classes
      (``NewsCategoryShuffledOOD``)
    """

    info = _INFO

    _dataset_in = partial(NewsCategory, subset="ind")
    _datasets_out = [
        ("NewsCategoryOOD", partial(NewsCategory, subset="ood")),
        ("TwitterTopic", TwitterTopic),
        _SST2,
        _IMDB,
        _YELP,
        ("LanguageDetection", LanguageDetection),
        ("NewsCategoryShuffledID", partial(NewsCategory, subset="ind", shuffled=True)),
        ("NewsCategoryShuffledOOD", partial(NewsCategory, subset="ood", shuffled=True)),
    ]


class Computer_TrustworthyAI(_TrustworthyAI):
    """
    Replicates the benchmark for semantic shift with the *computer* topic of 20 Newsgroups as ID data.

    Outlier datasets are the topics ``Politics`` and ``Sports``, which are also the entries of ``ood_names``.
    """

    info = _INFO

    _dataset_in = _COMPUTER[1]
    _datasets_out = [_POLITICS, _SPORTS]


class Politics_TrustworthyAI(_TrustworthyAI):
    """
    Replicates the benchmark for semantic shift with the *politics* topic of 20 Newsgroups as ID data.

    Outlier datasets are the topics ``Computer`` and ``Sports``, which are also the entries of ``ood_names``.
    """

    info = _INFO

    _dataset_in = _POLITICS[1]
    _datasets_out = [_COMPUTER, _SPORTS]


class Sports_TrustworthyAI(_TrustworthyAI):
    """
    Replicates the benchmark for semantic shift with the *sports* topic of 20 Newsgroups as ID data.

    Outlier datasets are the topics ``Computer`` and ``Politics``, which are also the entries of ``ood_names``.
    """

    info = _INFO

    _dataset_in = _SPORTS[1]
    _datasets_out = [_COMPUTER, _POLITICS]


class SST2_TrustworthyAI(_TrustworthyAI):
    """
    Replicates the benchmark for background shift with SST-2 as ID data.

    Outlier datasets are ``IMDB`` and ``YelpPolarity``, which are also the entries of ``ood_names``. All datasets
    contain reviews with the same two classes.

    The authors split the labelled samples of SST-2 randomly, so the splits differ from those of
    :class:`SST2 <pytorch_ood.dataset.txt.SST2>`. Since many samples are phrases of the same sentence, the test
    split can contain parts of training sentences.
    """

    info = _INFO

    _dataset_in = _SST2[1]
    _datasets_out = [_IMDB, _YELP]


class IMDB_TrustworthyAI(_TrustworthyAI):
    """
    Replicates the benchmark for background shift with IMDB as ID data.

    Outlier datasets are ``SST2`` and ``YelpPolarity``, which are also the entries of ``ood_names``. All datasets
    contain reviews with the same two classes.
    """

    info = _INFO

    _dataset_in = _IMDB[1]
    _datasets_out = [_SST2, _YELP]


class Yelp_TrustworthyAI(_TrustworthyAI):
    """
    Replicates the benchmark for background shift with a subset of Yelp Polarity as ID data.

    Outlier datasets are ``SST2`` and ``IMDB``, which are also the entries of ``ood_names``. All datasets
    contain reviews with the same two classes.
    """

    info = _INFO

    _dataset_in = _YELP[1]
    _datasets_out = [_SST2, _IMDB]
