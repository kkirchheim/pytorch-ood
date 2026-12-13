"""
Text datasets for OOD detection.
"""

from .clinc import CLINC150
from .glue import RTE, SST2
from .imdb import IMDB
from .multi30k import Multi30k
from .newsgroups import NewsGroup20
from .reuters import Reuters8, Reuters52
from .snli import SNLI
from .trustworthyai import (
    LanguageDetection,
    NewsCategory,
    NewsGroup20Raw,
    TwitterTopic,
    YelpPolarity,
)
from .wiki import WikiText2, WikiText103
from .wmt16 import WMT16Sentences
