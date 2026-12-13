"""
Datasets distributed as part of the GLUE benchmark.
"""

import zipfile
from typing import Dict, List, Tuple

from ...api import DatasetInfo, Paper, Role, Task
from .base import TextDatasetBase


def _read_tsv(path: str, member: str) -> List[Dict[str, str]]:
    """
    Reads a tab-separated file from a zip archive. Quotes have no special meaning in the GLUE files.
    """
    with zipfile.ZipFile(path) as archive:
        lines = archive.read(member).decode("utf8").split("\n")
    header = lines[0].split("\t")
    return [dict(zip(header, line.split("\t"))) for line in lines[1:] if line]


class SST2(TextDatasetBase):
    """
    Binary version of the Stanford Sentiment Treebank, as distributed with GLUE.

    Contains phrases and sentences from movie reviews in two classes, ``negative`` and ``positive``. Each item is
    a tuple ``(text, target)`` of a :class:`str` and the integer class index. The texts are tokenized
    and lower case, stop words are not removed.

    The splits are ``train`` (67,349 samples, mostly phrases) and ``val`` (872 sentences). GLUE does not publish
    the labels of its test split, so it is not available here; papers usually evaluate on ``val``.

    The authors do not state a license for the data.
    """

    info = DatasetInfo(
        task=Task.CLASSIFICATION,
        roles={Role.IN_DISTRIBUTION, Role.OOD_TEST},
        license=None,
        paper=Paper(
            title="Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank",
            venue="EMNLP",
            year=2013,
            url="https://aclanthology.org/D13-1170",
        ),
        homepage="https://nlp.stanford.edu/sentiment/",
        ai_coded=True,
    )

    _archive = (
        "https://dl.fbaipublicfiles.com/glue/data/SST-2.zip",
        "SST-2.zip",
        "9f81648d4199384278b86e315dac217c",
    )
    resources = {"train": _archive, "val": _archive}
    class_names = ["negative", "positive"]

    def _load_data(self, path: str) -> Tuple[List[str], List[int]]:
        member = {"train": "SST-2/train.tsv", "val": "SST-2/dev.tsv"}[self.split]
        rows = _read_tsv(path, member)
        return [row["sentence"].strip() for row in rows], [int(row["label"]) for row in rows]


class RTE(TextDatasetBase):
    """
    Recognizing Textual Entailment, as distributed with GLUE, which combines the data of the RTE1, RTE2, RTE3 and
    RTE5 challenges.

    Contains pairs of texts in two classes, ``entailment`` and ``not_entailment``. Each item is a tuple
    ``((premise, hypothesis), target)`` of two :class:`str` and the integer class index. Use ``transform`` to
    get a single text:

    .. code-block:: python

        dataset = RTE(root="data", split="val", transform=" ".join, download=True)

    The splits are ``train`` (2,490 samples) and ``val`` (277 samples). GLUE does not publish the labels of its
    test split, so it is not available here.

    GLUE does not state a license for the data, but refers to the licenses of the original datasets.
    """

    info = DatasetInfo(
        task=Task.CLASSIFICATION,
        roles={Role.OOD_TEST},
        license=None,
        paper=Paper(
            title="GLUE: A Multi-Task Benchmark and Analysis Platform for Natural Language Understanding",
            venue="ICLR",
            year=2019,
            url="https://arxiv.org/abs/1804.07461",
        ),
        homepage="https://gluebenchmark.com",
        ai_coded=True,
    )

    _archive = (
        "https://dl.fbaipublicfiles.com/glue/data/RTE.zip",
        "RTE.zip",
        "bef554d0cafd4ab6743488101c638539",
    )
    resources = {"train": _archive, "val": _archive}
    class_names = ["entailment", "not_entailment"]

    def _load_data(self, path: str) -> Tuple[List[Tuple[str, str]], List[int]]:
        member = {"train": "RTE/train.tsv", "val": "RTE/dev.tsv"}[self.split]
        rows = _read_tsv(path, member)
        data = [(row["sentence1"], row["sentence2"]) for row in rows]
        return data, [self.class_names.index(row["label"]) for row in rows]
