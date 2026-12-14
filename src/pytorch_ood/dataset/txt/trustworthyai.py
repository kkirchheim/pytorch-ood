"""
Text datasets in the version of the TrustworthyAI benchmark by Baran et al.

The authors split the datasets randomly and published the result at
https://github.com/mateuszbaransanok/TrustworthyAI, one archive per dataset. Each archive contains

* ``<name>/annotations/[<subset>/]<split>.txt`` with one line ``<path of the text> <class name>`` per sample
* ``<name>/annotations/[<subset>/]classes.txt`` with the class names
* ``<name>/texts/`` with one file per text
"""

import os
import zipfile
from typing import Callable, Dict, List, Optional, Tuple

from torchvision.datasets.utils import check_integrity

from ...api import DatasetInfo, Paper, Role, Task
from .base import TextDatasetBase


def _resources(file_id: str, name: str, md5: str, splits=("train", "val", "test")):
    # stored in a folder of its own, since the names of the archives are generic
    return {split: (file_id, f"trustworthyai/{name}.zip", md5) for split in splits}


class _TrustworthyAIDataset(TextDatasetBase):
    """
    Reads an archive of the benchmark. The first entry of each value in :attr:`resources` is the ID of the
    file on Google Drive.
    """

    #: the subsets of the dataset and their splits; the subset ``None`` contains all samples
    subsets: Dict[Optional[str], Tuple[str, ...]] = {None: ("train", "val", "test")}

    def __init__(
        self,
        root: str,
        split: str = "train",
        subset: Optional[str] = None,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        download: bool = False,
    ) -> None:
        if subset not in self.subsets:
            raise ValueError(f"Invalid subset: {subset}, possible values: {list(self.subsets)}")
        if split in self.resources and split not in self.subsets[subset]:
            raise ValueError(
                f"Invalid split for the subset {subset}: {split}, "
                f"possible values: {list(self.subsets[subset])}"
            )
        self.subset = subset
        super().__init__(root, split, transform, target_transform, download)

    def _download(self, url: str, filename: str, md5: str) -> None:
        path = os.path.join(self.root, filename)
        if check_integrity(path, md5):
            return

        try:
            import gdown
        except ImportError as e:
            raise RuntimeError(
                f"Downloading {type(self).__name__} requires the optional 'gdown' package "
                "(pip install gdown)."
            ) from e

        os.makedirs(os.path.dirname(path), exist_ok=True)
        gdown.download(id=url, output=path, quiet=False)
        if not check_integrity(path, md5):
            raise RuntimeError(f"Download failed, {path} not found or corrupted.")

    def _load_data(self, path: str) -> Tuple[List[str], List[int]]:
        name = os.path.splitext(os.path.basename(path))[0]
        folder = f"{name}/annotations/" + (f"{self.subset}/" if self.subset else "")

        with zipfile.ZipFile(path) as archive:

            def read(member: str) -> str:
                return archive.read(member).decode("utf8")

            self.class_names = read(folder + "classes.txt").splitlines()
            index = {clazz: i for i, clazz in enumerate(self.class_names)}

            texts, targets = [], []
            for line in read(f"{folder}{self.split}.txt").splitlines():
                text_path, _, clazz = line.partition(" ")
                texts.append(read(f"{name}/{text_path}"))
                targets.append(index[clazz])
        return texts, targets


class _SST2Resplit(_TrustworthyAIDataset):
    """The labelled samples of SST-2 in the random splits of the benchmark, see ``SST2`` for the original."""

    resources = _resources(
        "1_NSofIwnaUx0M4DWgx-FxmOjEboCDjFd", "sst2", "2709cd825d18d32f9b4a7b0152a951db"
    )


class _IMDBResplit(_TrustworthyAIDataset):
    """IMDB in the splits of the benchmark, which have a validation split, see ``IMDB`` for the original."""

    resources = _resources(
        "1oesOuKlY9H_fTF4P_fbjcOj9hBcLUAFj", "imdb", "e7ba58919484ba6267cbd32e2a5c7703"
    )


class YelpPolarity(_TrustworthyAIDataset):
    """
    Yelp reviews with binary sentiment labels.

    Contains two classes, ``negative`` and ``positive``. Each item is a tuple ``(text, target)`` of a :class:`str`
    and the integer class index. Line breaks are contained as the two characters ``\\n``.

    The splits are ``train`` (532,000 samples), ``val`` (28,000) and ``test`` (38,000). The subset ``small`` contains
    a random selection of 50,000, 5,000 and 20,000 of them, and is the one used by Baran et al.

    The data is downloaded from the Google Drive of Baran et al., who separated ``val`` from the original
    training split. This requires the optional dependency ``gdown`` (``pip install gdown``).

    The data originates from the Yelp Dataset Challenge. The terms of Yelp only permit non-commercial, academic use.
    """

    info = DatasetInfo(
        task=Task.CLASSIFICATION,
        roles={Role.IN_DISTRIBUTION, Role.OOD_TEST},
        license="Yelp dataset terms of use (non-commercial, academic)",
        paper=Paper(
            title="Character-level Convolutional Networks for Text Classification",
            venue="NeurIPS",
            year=2015,
            url="https://arxiv.org/abs/1509.01626",
        ),
        homepage="https://huggingface.co/datasets/fancyzhx/yelp_polarity",
        ai_coded=True,
    )

    resources = _resources(
        "188n0L7KAkofAGyOhwvwTTS08YdRlId-P", "yelp_polarity", "11559ed9be89061b38ba9c397d4d5c48"
    )
    subsets = {None: ("train", "val", "test"), "small": ("train", "val", "test")}

    def __init__(
        self,
        root: str,
        split: str = "train",
        subset: Optional[str] = None,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        download: bool = False,
    ) -> None:
        """
        :param root: directory in which the data is stored, or looked up if it was downloaded before
        :param split: one of ``train``, ``val`` and ``test``
        :param subset: ``small``, or ``None`` for all samples
        :param transform: function applied to the text
        :param target_transform: function applied to the target
        :param download: download the data to ``root`` if it is not found there
        :raises ValueError: if ``split`` or ``subset`` is invalid
        :raises RuntimeError: if the data is not found in ``root``, or corrupted
        """
        super().__init__(root, split, subset, transform, target_transform, download)


class NewsCategory(_TrustworthyAIDataset):
    """
    Headlines of news articles from HuffPost.

    Each item is a tuple ``(text, target)`` of a :class:`str` and the integer class index, which is the position
    of the class in ``class_names``. Baran et al. merged the 42 original categories into 17 classes and left
    out the categories *women*, *black voices* and *latino voices*. They use the seven largest classes as ID data and the
    others as OOD data. There are three subsets:

    * ``None``: all 17 classes, with the splits ``train``, ``val`` and ``test``
    * ``ind``: the classes *entertainment*, *healthy_living*, *news*, *parents*, *politics*, *style* and *travel*, with
      the splits ``train`` (66,223 samples), ``val`` (26,475) and ``test`` (39,688)
    * ``ood``: the classes *arts*, *business*, *crime*, *education*, *environment*, *food_&_drink*,
      *home_&_living*, *queer_voices*, *religion* and *science*, with the split ``test`` (48,522)

    With ``shuffled=True``, each text consists of words drawn from all texts of its class instead. The number
    of words per text is preserved.

    The data is downloaded from the Google Drive of Baran et al. This requires the optional dependency
    ``gdown`` (``pip install gdown``).
    """

    info = DatasetInfo(
        task=Task.CLASSIFICATION,
        roles={Role.BENCHMARK},
        license="CC-BY-4.0",
        paper=Paper(
            title="News Category Dataset",
            venue="arXiv",
            year=2022,
            url="https://arxiv.org/abs/2209.11429",
        ),
        homepage="https://www.kaggle.com/datasets/rmisra/news-category-dataset",
        ai_coded=True,
    )

    resources = _resources(
        "13WkXz1YeiY1xTmOUO2c-BimSFP_XvIHU", "news_category", "0e4b0519e9a15802db833774ee516935"
    )
    _shuffled_resources = _resources(
        "1T1Gh5Uqek08SDYn_hujkF7uZuTBIf8V3",
        "news_category_random",
        "54d670a5e7c5433375154344eece10ce",
    )
    subsets = {
        None: ("train", "val", "test"),
        "ind": ("train", "val", "test"),
        "ood": ("test",),
    }

    def __init__(
        self,
        root: str,
        split: str = "train",
        subset: Optional[str] = None,
        shuffled: bool = False,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        download: bool = False,
    ) -> None:
        """
        :param root: directory in which the data is stored, or looked up if it was downloaded before
        :param split: one of ``train``, ``val`` and ``test``
        :param subset: ``ind``, ``ood``, or ``None`` for all classes
        :param shuffled: load the version with shuffled words
        :param transform: function applied to the text
        :param target_transform: function applied to the target
        :param download: download the data to ``root`` if it is not found there
        :raises ValueError: if ``split`` or ``subset`` is invalid
        :raises RuntimeError: if the data is not found in ``root``, or corrupted
        """
        if shuffled:
            self.resources = self._shuffled_resources
        self.shuffled = shuffled
        super().__init__(root, split, subset, transform, target_transform, download)


class TwitterTopic(_TrustworthyAIDataset):
    """
    Tweets with one of six topics, in the version used by Baran et al.

    Each item is a tuple ``(text, target)`` of a :class:`str` and the integer class index, which is the position
    of the class in ``class_names``. The only split is ``test`` with 3,184 tweets.

    The data is downloaded from the Google Drive of Baran et al. This requires the optional dependency
    ``gdown`` (``pip install gdown``).

    The authors of the dataset do not name a specific license.
    """

    info = DatasetInfo(
        task=Task.CLASSIFICATION,
        roles={Role.OOD_TEST},
        license=None,
        paper=Paper(
            title="Twitter Topic Classification",
            venue="COLING",
            year=2022,
            url="https://arxiv.org/abs/2209.09824",
        ),
        homepage="https://huggingface.co/datasets/cardiffnlp/tweet_topic_single",
        ai_coded=True,
    )

    resources = _resources(
        "1yrdykCfbdS-mpz_FIe_REgTqxjOcF6lz",
        "twitter_topic",
        "e2373a166d8fb8cfc8c396b5970fa3e4",
        splits=("test",),
    )
    subsets = {None: ("test",)}

    def __init__(
        self,
        root: str,
        split: str = "test",
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        download: bool = False,
    ) -> None:
        """
        :param root: directory in which the data is stored, or looked up if it was downloaded before
        :param split: only ``test`` is available
        :param transform: function applied to the text
        :param target_transform: function applied to the target
        :param download: download the data to ``root`` if it is not found there
        :raises ValueError: if ``split`` is invalid
        :raises RuntimeError: if the data is not found in ``root``, or corrupted
        """
        super().__init__(root, split, None, transform, target_transform, download)


class LanguageDetection(_TrustworthyAIDataset):
    """
    Texts in nine languages that use the Latin alphabet, without English, in the version used by Baran et al.

    Each item is a tuple ``(text, target)`` of a :class:`str` and the integer class index, which is the position
    of the language in ``class_names``. The only split is ``test`` with 5,864 texts.

    The data is downloaded from the Google Drive of Baran et al. This requires the optional dependency
    ``gdown`` (``pip install gdown``).
    """

    info = DatasetInfo(
        task=Task.CLASSIFICATION,
        roles={Role.OOD_TEST},
        license="CC0-1.0",
        homepage="https://www.kaggle.com/datasets/basilb2s/language-detection",
        ai_coded=True,
    )

    resources = _resources(
        "1b8okcX56er_MJQqi_LfwsdlrzVQS5unx",
        "language",
        "0894959c0acdf73e040d4e56c6b8ff68",
        splits=("test",),
    )
    subsets = {None: ("test",)}

    def __init__(
        self,
        root: str,
        split: str = "test",
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        download: bool = False,
    ) -> None:
        """
        :param root: directory in which the data is stored, or looked up if it was downloaded before
        :param split: only ``test`` is available
        :param transform: function applied to the text
        :param target_transform: function applied to the target
        :param download: download the data to ``root`` if it is not found there
        :raises ValueError: if ``split`` is invalid
        :raises RuntimeError: if the data is not found in ``root``, or corrupted
        """
        super().__init__(root, split, None, transform, target_transform, download)


class NewsGroup20Raw(_TrustworthyAIDataset):
    """
    The 20 Newsgroups dataset with the original texts, in the splits of Baran et al.

    In contrast to :class:`NewsGroup20 <pytorch_ood.dataset.txt.NewsGroup20>`, the texts contain stop words,
    punctuation and the ``From`` and ``Subject`` headers. Each item is a tuple ``(text, target)`` of a
    :class:`str` and the integer class index, which is the position of the class in ``class_names``.

    The splits are ``train``, ``val`` and ``test``. There are four subsets:

    * ``None``: all 20 classes
    * ``computer``: the five groups ``comp.*``
    * ``politics``: the three groups ``talk.politics.*`` and ``talk.religion.misc``
    * ``sports``: the four groups ``rec.*``, which include autos and motorcycles

    The data is downloaded from the Google Drive of Baran et al. This requires the optional dependency
    ``gdown`` (``pip install gdown``).
    """

    info = DatasetInfo(
        task=Task.CLASSIFICATION,
        roles={Role.IN_DISTRIBUTION, Role.OOD_TEST},
        license=None,
        homepage="http://qwone.com/~jason/20Newsgroups/",
        ai_coded=True,
    )

    resources = _resources(
        "1vCsQwrvvbZLB1vl32C1SiXSonfD9zq6G", "20_news_groups", "bf0f12036b1741ab41320f39e004ad86"
    )
    subsets = {
        None: ("train", "val", "test"),
        "computer": ("train", "val", "test"),
        "politics": ("train", "val", "test"),
        "sports": ("train", "val", "test"),
    }

    def __init__(
        self,
        root: str,
        split: str = "train",
        subset: Optional[str] = None,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        download: bool = False,
    ) -> None:
        """
        :param root: directory in which the data is stored, or looked up if it was downloaded before
        :param split: one of ``train``, ``val`` and ``test``
        :param subset: ``computer``, ``politics``, ``sports``, or ``None`` for all classes
        :param transform: function applied to the text
        :param target_transform: function applied to the target
        :param download: download the data to ``root`` if it is not found there
        :raises ValueError: if ``split`` or ``subset`` is invalid
        :raises RuntimeError: if the data is not found in ``root``, or corrupted
        """
        super().__init__(root, split, subset, transform, target_transform, download)
