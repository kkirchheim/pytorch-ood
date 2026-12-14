"""
Tests the labelled text datasets on small archives in the format of the originals.
"""

import hashlib
import io
import json
import sys
import tarfile
import zipfile

import pytest

from pytorch_ood.dataset.txt import CLINC150, IMDB, RTE, SNLI, SST2

CLASSES = [CLINC150, IMDB, RTE, SNLI, SST2]


def _install(monkeypatch, cls, root, content: bytes):
    """Writes ``content`` as the file of every split, and makes ``cls`` expect its checksum."""
    md5 = hashlib.md5(content).hexdigest()
    resources = {split: (url, name, md5) for split, (url, name, _) in cls.resources.items()}
    for _, name, _ in resources.values():
        (root / name).write_bytes(content)
    monkeypatch.setattr(cls, "resources", resources)


def _zip(files) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return buffer.getvalue()


def _items(dataset):
    return [dataset[i] for i in range(len(dataset))]


@pytest.mark.parametrize("cls", CLASSES)
def test_invalid_split_raises(cls, tmp_path):
    with pytest.raises(ValueError, match="Invalid split"):
        cls(str(tmp_path), split="foo")


@pytest.mark.parametrize("cls", CLASSES)
def test_corrupted_file_raises(cls, tmp_path):
    for _, name, _ in cls.resources.values():
        (tmp_path / name).write_bytes(b"not the data")
    with pytest.raises(RuntimeError, match="corrupted"):
        cls(str(tmp_path))


def test_sst2(tmp_path, monkeypatch):
    files = {
        "SST-2/train.tsv": 'sentence\tlabel\na "bad movie \t0\ngreat \t1\n',
        "SST-2/dev.tsv": "sentence\tlabel\nfine\t1\n",
    }
    _install(monkeypatch, SST2, tmp_path, _zip(files))

    assert _items(SST2(str(tmp_path))) == [('a "bad movie', 0), ("great", 1)]
    assert _items(SST2(str(tmp_path), split="val")) == [("fine", 1)]


def test_transforms(tmp_path, monkeypatch):
    _install(monkeypatch, SST2, tmp_path, _zip({"SST-2/train.tsv": "sentence\tlabel\nbad\t0\n"}))
    dataset = SST2(str(tmp_path), transform=str.upper, target_transform=lambda y: -1)
    assert dataset[0] == ("BAD", -1)


def test_rte(tmp_path, monkeypatch):
    header = "index\tsentence1\tsentence2\tlabel\n"
    files = {
        "RTE/train.tsv": header + "0\tA.\tB.\tnot_entailment\n1\tC.\tD.\tentailment\n",
        "RTE/dev.tsv": header + "0\tE.\tF.\tentailment\n",
    }
    _install(monkeypatch, RTE, tmp_path, _zip(files))

    assert _items(RTE(str(tmp_path))) == [(("A.", "B."), 1), (("C.", "D."), 0)]
    assert _items(RTE(str(tmp_path), split="val", transform=" ".join)) == [("E. F.", 0)]


def test_imdb(tmp_path, monkeypatch):
    files = {
        "aclImdb/README": "readme",
        "aclImdb/test/pos/0_9.txt": "good",
        "aclImdb/train/unsup/0_0.txt": "unlabelled",
        "aclImdb/train/pos/0_10.txt": "very good",
        "aclImdb/train/neg/10_1.txt": "awful",
        "aclImdb/train/neg/2_3.txt": "bad<br />",
    }
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, text in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(text)
            archive.addfile(member, io.BytesIO(text.encode("utf8")))
    _install(monkeypatch, IMDB, tmp_path, buffer.getvalue())

    assert _items(IMDB(str(tmp_path))) == [("bad<br />", 0), ("awful", 0), ("very good", 1)]
    assert _items(IMDB(str(tmp_path), split="test")) == [("good", 1)]


def test_clinc150(tmp_path, monkeypatch):
    content = {split: [] for split in CLINC150.resources}
    content["test"] = [["how do you say hi", "translate"], ["what time is it", "time"]]
    content["oos_test"] = [["who won", "oos"]]
    _install(monkeypatch, CLINC150, tmp_path, json.dumps(content).encode("utf8"))

    assert len(set(CLINC150.class_names)) == 150

    dataset = CLINC150(str(tmp_path), split="test")
    assert [CLINC150.class_names[y] for _, y in _items(dataset)] == ["translate", "time"]
    assert _items(CLINC150(str(tmp_path), split="oos_test")) == [("who won", -1)]


def test_snli_drops_pairs_without_label(tmp_path, monkeypatch):
    pyarrow = pytest.importorskip("pyarrow")
    from pyarrow.parquet import write_table

    table = pyarrow.table(
        {"premise": ["a", "b", "c"], "hypothesis": ["x", "y", "z"], "label": [2, -1, 0]}
    )
    buffer = io.BytesIO()
    write_table(table, buffer)
    _install(monkeypatch, SNLI, tmp_path, buffer.getvalue())

    assert _items(SNLI(str(tmp_path), split="test")) == [(("a", "x"), 2), (("c", "z"), 0)]


def test_snli_without_pyarrow_tells_how_to_install_it(tmp_path, monkeypatch):
    _install(monkeypatch, SNLI, tmp_path, b"not read")
    # None makes the import fail, also if pyarrow is installed
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)

    with pytest.raises(RuntimeError, match="pip install pyarrow"):
        SNLI(str(tmp_path), split="test")
