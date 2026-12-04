"""
Helpers shared by the filters of several datasets: Python parsing, the dev split and the course
exclusion list.

The dev split and the exclusion list depend only on the document key of the pipeline
(nanochat.datapipe.doc_key, the SHA-1 of the whitespace-normalized text), never on the alias being
built. Every alias of a dataset (e.g. tinygsm_train and tinygsm_linear) therefore holds out the same
dev documents, and the dev alias is disjoint from all of them.
Used by filters/codeparrot.py, filters/gsm8k.py, filters/tinygsm.py and filters/mbpp.py.
"""

import ast
import warnings
from functools import lru_cache

from nanochat.datapipe import doc_key
from nanochat.rl import excluded_problems

# The key is a 160-bit hex digest whose value modulo 1000 is uniform, so a bucket of `per_thousand`
# values holds that share of the documents.
BUCKETS = 1000
# What ast.parse raises on a text it cannot turn into a tree: bad syntax (including indentation and
# tab errors), null bytes (ValueError), and nesting too deep for the parser (RecursionError,
# MemoryError).
PARSE_ERRORS = (SyntaxError, ValueError, RecursionError, MemoryError)


def parse_python(text):
    """The syntax tree of `text` under the running interpreter, or None if it does not parse."""
    with warnings.catch_warnings():
        # Python 3.10 warns about e.g. invalid escape sequences ("\d") while parsing. Under
        # `-W error` such a warning becomes a SyntaxError, so ignoring the warnings makes the
        # decision independent of the warning settings.
        warnings.simplefilter("ignore", SyntaxWarning)
        warnings.simplefilter("ignore", DeprecationWarning)
        try:
            return ast.parse(text)
        except PARSE_ERRORS:
            return None


def in_dev_split(document, per_thousand):
    """True when the document key, read as an integer, modulo 1000 is below `per_thousand`."""
    return int(doc_key(document), 16) % BUCKETS < per_thousand


@lru_cache(maxsize=None)
def _course_exclusion_keys(source):
    """The document keys listed by nanochat/rl_exclude.json for "gsm8k", "tinygsm" or "mbpp"."""
    return excluded_problems(source)


def in_course_exclusion_list(document, source):
    """
    True when the document is on the course's own list of documents that overlap the evaluation
    pools. The pipeline drops these only from the RL problems (scripts/prepare_data.py); we drop
    them from SFT as well, because in SFT they would leak the pools just as much. The RL and SFT
    documents of a dataset are formatted by the same catalog task, so their keys agree.
    """
    return doc_key(document) in _course_exclusion_keys(source)
