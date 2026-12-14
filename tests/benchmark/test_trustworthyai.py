"""
Tests the TrustworthyAI benchmarks on small archives in the format of the originals.
"""

import pytest
import torch
from torch import nn

from pytorch_ood import benchmark as benchmarks
from pytorch_ood.detector import MaxSoftmax
from tests.helpers.trustworthyai import install_archives

#: beginning of the ID texts, and of the texts of each OOD dataset
EXPECTED = {
    "NewsCategory": (
        "news_category ind",
        {
            "NewsCategoryOOD": "news_category ood",
            "TwitterTopic": "twitter_topic None",
            "SST2": "sst2 None",
            "IMDB": "imdb None",
            "YelpPolarity": "yelp_polarity small",
            "LanguageDetection": "language None",
            "NewsCategoryShuffledID": "news_category_random ind",
            "NewsCategoryShuffledOOD": "news_category_random ood",
        },
    ),
    "Computer": (
        "20_news_groups computer",
        {"Politics": "20_news_groups politics", "Sports": "20_news_groups sports"},
    ),
    "Politics": (
        "20_news_groups politics",
        {"Computer": "20_news_groups computer", "Sports": "20_news_groups sports"},
    ),
    "Sports": (
        "20_news_groups sports",
        {"Computer": "20_news_groups computer", "Politics": "20_news_groups politics"},
    ),
    "SST2": ("sst2 None", {"IMDB": "imdb None", "YelpPolarity": "yelp_polarity small"}),
    "IMDB": ("imdb None", {"SST2": "sst2 None", "YelpPolarity": "yelp_polarity small"}),
    "Yelp": ("yelp_polarity small", {"SST2": "sst2 None", "IMDB": "imdb None"}),
}


def _suite(name):
    return getattr(benchmarks, f"{name}_TrustworthyAI")


def _items(dataset):
    return [dataset[i] for i in range(len(dataset))]


@pytest.mark.parametrize("name", EXPECTED)
def test_datasets(name, tmp_path, monkeypatch):
    install_archives(tmp_path, monkeypatch)
    prefix_in, prefixes_out = EXPECTED[name]

    benchmark = _suite(name)(str(tmp_path), transform=None)

    assert _items(benchmark.train_set()) == [
        (f"{prefix_in} train b", 1),
        (f"{prefix_in} train a", 0),
    ]
    assert _items(benchmark.val_set()) == [(f"{prefix_in} val b", 1), (f"{prefix_in} val a", 0)]
    test_in = [(f"{prefix_in} test b", 1), (f"{prefix_in} test a", 0)]
    assert _items(benchmark.test_sets(unknown=False)[0]) == test_in

    assert benchmark.ood_names == list(prefixes_out)
    for dataset, prefix in zip(benchmark.test_sets(), prefixes_out.values()):
        assert _items(dataset) == test_in + [(f"{prefix} test b", -1), (f"{prefix} test a", -1)]


def test_evaluate(tmp_path, monkeypatch):
    install_archives(tmp_path, monkeypatch)

    def transform(text):
        tokens = [ord(c) for c in text[:16]]
        return torch.tensor(tokens + [0] * (16 - len(tokens)))

    torch.manual_seed(0)
    model = nn.Sequential(nn.Embedding(128, 4), nn.Flatten(), nn.Linear(64, 2)).eval()
    benchmark = _suite("NewsCategory")(str(tmp_path), transform=transform)

    results = benchmark.evaluate(MaxSoftmax(model), loader_kwargs={"batch_size": 2})

    assert [result["Dataset"] for result in results] == benchmark.ood_names
    assert all(0 <= result["AUROC"] <= 1 for result in results)
