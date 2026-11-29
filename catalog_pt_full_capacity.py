"""Route original approved documents by whole-row fit, without a quality cutoff.

The stock builder does the catalog read, normalized deduplication, suite filter,
and split. All predicates are deterministic functions of the unchanged document.
"""

import ast
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path

from catalog_pt_code_election import FILENAME
from nanochat.common import get_base_dir
from nanochat.tokenizer import RustBPETokenizer
from scripts.data_audit.pretrain_filters import keep_finemath_provenance_v4
from scripts.data_audit.pretrain_quality import (
    _arithmetic_evidence,
    _CodeEvidence,
    _code_evidence,
    _code_evidence_key,
    _tree_has_own_logic,
)

_CONTEXT = 1024


def _cache_root():
    configured = os.environ.get("NANOCHAT_BASE_DIR")
    if not configured:
        return get_base_dir()
    # Preserve symlink/.. traversal while keying relative caches by the working directory.
    return configured if os.path.isabs(configured) else os.path.join(os.getcwd(), configured)


@lru_cache(maxsize=1)
def _tokenizer(base_dir):
    return RustBPETokenizer.from_directory(str(Path(base_dir) / "tokenizer"))


def _fits_stock_row(document):
    # Stock packs T+1 positions for shifted inputs/targets; BOS takes one.
    # A T-token original may be complete in the packed row, even though its
    # last token is then a target rather than part of the input sequence.
    # Explicit build roots already exist; avoid the stock directory creation check per row.
    return len(_tokenizer(_cache_root()).encode(document)) <= _CONTEXT


def _fit_logic(document):
    try:
        tree = ast.parse(document)
    except (SyntaxError, ValueError, RecursionError, OverflowError):
        return False
    return _tree_has_own_logic(tree) and _fits_stock_row(document)


@lru_cache(maxsize=1)
def _nonrepresentative_code_copies(base_dir):
    receipt = json.loads((Path(base_dir) / FILENAME).read_text())
    return frozenset(
        bytes.fromhex(copy['exact_sha256'])
        for groups in (receipt['cross_route_equivalent'], receipt['invalid_indentation_mates'])
        for election in groups
        for copy in election['other_copies']
    )


def _code_route(document, record, wants_fit):
    key = _code_evidence_key(document)
    evidence = _code_evidence(document, record, key, needs_logic=True)
    if evidence in (_CodeEvidence.INELIGIBLE, _CodeEvidence.ILLUSTRATED):
        return False
    if (evidence is _CodeEvidence.BROAD_WITH_LOGIC and _fits_stock_row(document)) != wants_fit:
        return False
    copies = _nonrepresentative_code_copies(_cache_root())
    # A malformed Unicode original is not cacheable; keep the original hash failure
    # if such a document would be checked against a nonempty election.
    return not copies or (key if key is not None else sha256(document.encode()).digest()) not in copies


def keep_codeparrot_fit_logic(document, record):
    return _code_route(document, record, True)


def keep_codeparrot_other(document, record):
    return _code_route(document, record, False)


def _finemath_route(document, record, wants_fit):
    has_equation = "=" in document
    if wants_fit and not has_equation:
        return False
    if not keep_finemath_provenance_v4(document, record):
        return False
    if not has_equation:
        return True
    exact, worked = _arithmetic_evidence(document)
    return not worked and (exact and _fits_stock_row(document)) == wants_fit


def keep_finemath_fit_exact(document, record):
    return _finemath_route(document, record, True)


def keep_finemath_other(document, record):
    return _finemath_route(document, record, False)
