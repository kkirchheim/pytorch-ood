from typing import List, Tuple

from ...api import DatasetInfo, Paper, Role, Task
from .base import TextDatasetBase

_URL = (
    "https://huggingface.co/datasets/stanfordnlp/snli/resolve/"
    "cdb5c3d5eed6ead6e5a341c8e56e669bb666725b/plain_text/"
)


class SNLI(TextDatasetBase):
    """
    Stanford Natural Language Inference corpus.

    Contains pairs of sentences in three classes, ``entailment``, ``neutral`` and ``contradiction``. Each item is a
    tuple ``((premise, hypothesis), target)`` of two :class:`str` and the integer class index. Use ``transform``
    to get a single text, for example only the hypothesis:

    .. code-block:: python

        dataset = SNLI(root="data", split="test", transform=lambda pair: pair[1], download=True)

    The splits are ``train`` (549,367 samples), ``val`` (9,842) and ``test`` (9,824). As is common, pairs for which
    the annotators did not agree on a label are left out.

    Reading the files requires the optional dependency ``pyarrow`` (``pip install pyarrow``).
    """

    info = DatasetInfo(
        task=Task.CLASSIFICATION,
        roles={Role.OOD_TEST},
        license="CC-BY-SA-4.0",
        paper=Paper(
            title="A large annotated corpus for learning natural language inference",
            venue="EMNLP",
            year=2015,
            url="https://aclanthology.org/D15-1075",
        ),
        homepage="https://nlp.stanford.edu/projects/snli/",
        ai_coded=True,
    )

    resources = {
        "train": (
            _URL + "train-00000-of-00001.parquet",
            "snli-train.parquet",
            "1c9cbb679a04ec6bf869d0b098132deb",
        ),
        "val": (
            _URL + "validation-00000-of-00001.parquet",
            "snli-val.parquet",
            "f233e2c4ec79e6b7d42f4e3d8a45db17",
        ),
        "test": (
            _URL + "test-00000-of-00001.parquet",
            "snli-test.parquet",
            "653416ad75c1383648d36afe73614766",
        ),
    }
    class_names = ["entailment", "neutral", "contradiction"]

    def _load_data(self, path: str) -> Tuple[List[Tuple[str, str]], List[int]]:
        try:
            from pyarrow.parquet import read_table
        except ImportError as e:
            raise RuntimeError(
                "Reading SNLI requires the optional 'pyarrow' package (pip install pyarrow)."
            ) from e

        columns = read_table(path).to_pydict()
        rows = zip(columns["premise"], columns["hypothesis"], columns["label"])
        # pairs without a gold label are marked with -1, which would denote OOD data here
        samples = [((premise, hypothesis), y) for premise, hypothesis, y in rows if y >= 0]
        return [pair for pair, _ in samples], [y for _, y in samples]
