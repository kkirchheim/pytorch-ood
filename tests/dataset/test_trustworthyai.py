"""
Tests the datasets of the TrustworthyAI benchmark on small archives in the format of the originals.
"""

import shutil
import sys
from types import SimpleNamespace

import pytest

from pytorch_ood.dataset.txt import NewsCategory, NewsGroup20Raw, TwitterTopic, YelpPolarity
from tests.helpers.trustworthyai import CLASSES, install_archives

CASES = [
    (cls, subset, split)
    for cls in CLASSES
    for subset in cls.subsets
    for split in cls.subsets[subset]
]


@pytest.mark.parametrize("cls,subset,split", CASES)
def test_every_subset_and_split_is_read(cls, subset, split, tmp_path, monkeypatch):
    install_archives(tmp_path, monkeypatch)
    kwargs = {} if subset is None else {"subset": subset}

    dataset = cls(str(tmp_path), split=split, **kwargs)

    assert dataset.class_names == ["a", "b"]
    (first, y_first), (second, y_second) = dataset[0], dataset[1]
    assert first.endswith(f" {subset} {split} b") and second.endswith(f" {subset} {split} a")
    assert (y_first, y_second) == (1, 0)


def test_shuffled_news_category_reads_the_other_archive(tmp_path, monkeypatch):
    install_archives(tmp_path, monkeypatch)
    assert NewsCategory(str(tmp_path))[0][0].startswith("news_category ")
    shuffled = NewsCategory(str(tmp_path), subset="ood", split="test", shuffled=True)
    assert shuffled[0][0].startswith("news_category_random ood test")
    # the choice must not leak to other instances
    assert NewsCategory(str(tmp_path))[0][0].startswith("news_category ")


def test_invalid_arguments_raise(tmp_path):
    with pytest.raises(ValueError, match="Invalid subset"):
        NewsGroup20Raw(str(tmp_path), subset="cooking")
    with pytest.raises(ValueError, match="Invalid split"):
        YelpPolarity(str(tmp_path), split="foo")
    with pytest.raises(ValueError, match="Invalid split"):
        NewsCategory(str(tmp_path), subset="ood", split="train")
    with pytest.raises(ValueError, match="Invalid split"):
        TwitterTopic(str(tmp_path), split="train")


def test_download(tmp_path, monkeypatch):
    install_archives(tmp_path / "remote", monkeypatch)
    file_id, filename, _ = TwitterTopic.resources["test"]
    calls = []

    def download(id, output, quiet):
        calls.append(id)
        shutil.copy(tmp_path / "remote" / filename, output)

    monkeypatch.setitem(sys.modules, "gdown", SimpleNamespace(download=download))

    root = str(tmp_path / "root")
    assert len(TwitterTopic(root, download=True)) == 2
    # not downloaded again
    assert len(TwitterTopic(root, download=True)) == 2
    assert calls == [file_id]


def test_failed_download_raises(tmp_path, monkeypatch):
    def download(id, output, quiet):
        with open(output, "w") as f:
            f.write("quota exceeded")

    monkeypatch.setitem(sys.modules, "gdown", SimpleNamespace(download=download))
    with pytest.raises(RuntimeError, match="corrupted"):
        TwitterTopic(str(tmp_path), download=True)


def test_download_without_gdown_tells_how_to_install_it(tmp_path, monkeypatch):
    # None makes the import fail, also if gdown is installed
    monkeypatch.setitem(sys.modules, "gdown", None)
    with pytest.raises(RuntimeError, match="pip install gdown"):
        TwitterTopic(str(tmp_path), download=True)
