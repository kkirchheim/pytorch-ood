import tarfile
from typing import List, Tuple

from ...api import DatasetInfo, Paper, Role, Task
from .base import TextDatasetBase


class IMDB(TextDatasetBase):
    """
    Large Movie Review Dataset with reviews from IMDb.

    Contains two classes, ``negative`` and ``positive``. Each item is a tuple ``(text, target)`` of a :class:`str`
    and the integer class index. The texts are the original reviews, including HTML line breaks (``<br />``).

    The splits are ``train`` and ``test`` with 25,000 samples each, sorted by class. The 50,000 unlabelled reviews
    of the original dataset are not included. The archive is not extracted, reading a split takes several seconds.

    The authors do not state a license for the data, but ask to cite their paper.
    """

    info = DatasetInfo(
        task=Task.CLASSIFICATION,
        roles={Role.IN_DISTRIBUTION, Role.OOD_TEST},
        license=None,
        paper=Paper(
            title="Learning Word Vectors for Sentiment Analysis",
            venue="ACL",
            year=2011,
            url="https://aclanthology.org/P11-1015",
        ),
        homepage="https://ai.stanford.edu/~amaas/data/sentiment/",
        ai_coded=True,
    )

    _archive = (
        "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz",
        "aclImdb_v1.tar.gz",
        "7c2ac02c03563afcf9b574c7e56c153a",
    )
    resources = {"train": _archive, "test": _archive}
    class_names = ["negative", "positive"]

    def _load_data(self, path: str) -> Tuple[List[str], List[int]]:
        folders = {f"aclImdb/{self.split}/neg": 0, f"aclImdb/{self.split}/pos": 1}
        samples = []
        with tarfile.open(path, "r:gz") as archive:
            for member in archive:
                folder, _, name = member.name.rpartition("/")
                if member.isfile() and folder in folders:
                    # files are named <review id>_<rating>.txt
                    review_id = int(name.split("_")[0])
                    text = archive.extractfile(member).read().decode("utf8")
                    samples.append((folders[folder], review_id, text))
        samples.sort()
        return [text for _, _, text in samples], [target for target, _, _ in samples]
