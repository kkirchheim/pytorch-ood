"""Small archives in the format of the TrustworthyAI benchmark."""

import hashlib
import zipfile
from pathlib import Path

from pytorch_ood.dataset.txt import (
    LanguageDetection,
    NewsCategory,
    NewsGroup20Raw,
    TwitterTopic,
    YelpPolarity,
)
from pytorch_ood.dataset.txt.trustworthyai import _IMDBResplit, _SST2Resplit

CLASSES = [
    LanguageDetection,
    NewsCategory,
    NewsGroup20Raw,
    TwitterTopic,
    YelpPolarity,
    _IMDBResplit,
    _SST2Resplit,
]


def write_archive(path: Path, subsets) -> str:
    """
    Writes an archive in which each split of each subset has one text for each of the classes ``a`` and ``b``,
    ``"<archive> <subset> <split> <class>"``.

    :return: checksum of the archive
    """
    name = path.stem
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        i = 0
        for subset, splits in subsets.items():
            folder = f"{name}/annotations/" + (f"{subset}/" if subset else "")
            archive.writestr(folder + "classes.txt", "a\nb")
            for split in splits:
                lines = []
                for clazz in ("b", "a"):
                    archive.writestr(f"{name}/texts/0/{i}.txt", f"{name} {subset} {split} {clazz}")
                    lines.append(f"texts/0/{i}.txt {clazz}")
                    i += 1
                archive.writestr(f"{folder}{split}.txt", "\n".join(lines))
    return hashlib.md5(path.read_bytes()).hexdigest()


def install_archives(root: Path, monkeypatch) -> None:
    """Writes an archive for every dataset to ``root``, and makes the datasets expect their checksums."""
    for cls in CLASSES:
        for attribute in ("resources", "_shuffled_resources"):
            resources = getattr(cls, attribute, None)
            if resources is None:
                continue
            file_id, filename, _ = resources["test"]
            md5 = write_archive(root / filename, cls.subsets)
            monkeypatch.setattr(
                cls, attribute, {split: (file_id, filename, md5) for split in resources}
            )
