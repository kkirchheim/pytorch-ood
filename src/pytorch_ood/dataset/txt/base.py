"""
Shared code of the labelled text datasets.
"""

import logging
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

from torch.utils.data import Dataset
from torchvision.datasets.utils import check_integrity, download_url

log = logging.getLogger(__name__)


class TextDatasetBase(Dataset):
    """
    Base class for text datasets in which each split is read from a single downloaded file.

    Subclasses define :attr:`resources` and implement :meth:`_load_data`.
    """

    #: for each split, the URL, the filename in ``root`` and the MD5 checksum of the file that contains it
    resources: Dict[str, Tuple[str, str, str]] = {}
    #: names of the classes; a target is the index of its class in this list
    class_names: List[str] = []

    def __init__(
        self,
        root: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        download: bool = False,
    ) -> None:
        """
        :param root: directory in which the data is stored, or looked up if it was downloaded before
        :param split: the split to load, one of the keys of :attr:`resources`
        :param transform: function applied to the text
        :param target_transform: function applied to the target
        :param download: download the data to ``root`` if it is not found there
        :raises ValueError: if ``split`` is invalid
        :raises RuntimeError: if the data is not found in ``root``, or corrupted
        """
        super().__init__()

        if split not in self.resources:
            raise ValueError(f"Invalid split: {split}, possible values: {list(self.resources)}")

        self.root = os.path.expanduser(root)
        self.split = split
        self.transform = transform
        self.target_transform = target_transform

        url, filename, md5 = self.resources[split]
        path = os.path.join(self.root, filename)

        if download:
            self._download(url, filename, md5)
        elif not check_integrity(path, md5):
            raise RuntimeError(
                f"{path} not found or corrupted. You can use download=True to download it."
            )

        self._data, self._targets = self._load_data(path)
        log.debug(f"Loaded {len(self._data)} samples")

    def _download(self, url: str, filename: str, md5: str) -> None:
        """
        Downloads the file to ``root`` if it is not found there.
        """
        download_url(url, self.root, filename, md5)

    def _load_data(self, path: str) -> Tuple[List[Any], List[int]]:
        """
        :param path: path of the file that contains the split
        :return: texts and targets
        """
        raise NotImplementedError

    def __getitem__(self, index: int) -> Tuple[Any, Any]:
        """
        :param index: index of the sample
        :return: tuple ``(text, target)``, after applying ``transform`` and ``target_transform``
        """
        x, y = self._data[index], self._targets[index]

        if self.transform is not None:
            x = self.transform(x)
        if self.target_transform is not None:
            y = self.target_transform(y)
        return x, y

    def __len__(self) -> int:
        return len(self._data)
