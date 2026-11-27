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
    _exact_line_outcomes,
    _exact_outcome,
    _has_worked_pair,
    keep_codeparrot_broad_v4,
)

_CONTEXT = 1024
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_INNER_SCOPES = _FUNCTIONS + (ast.ClassDef, ast.Lambda)
_LOGIC = (
    ast.BinOp, ast.BoolOp, ast.Compare, ast.If, ast.IfExp, ast.For, ast.AsyncFor,
    ast.While, ast.Try, ast.Match, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp,
)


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


def _has_own_logic(function):
    pending = list(function.body)
    while pending:
        node = pending.pop()
        if isinstance(node, _LOGIC):
            return True
        if not isinstance(node, _INNER_SCOPES):
            pending.extend(ast.iter_child_nodes(node))
    return False


def _fit_logic(document):
    try:
        tree = ast.parse(document)
    except (SyntaxError, ValueError, RecursionError, OverflowError):
        return False
    return any(isinstance(fn, _FUNCTIONS) and _has_own_logic(fn) for fn in tree.body) and _fits_stock_row(document)


def _route(document, record, broad, fit, wants_fit):
    return broad(document, record) and fit(document) == wants_fit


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
    if not _route(document, record, keep_codeparrot_broad_v4, _fit_logic, wants_fit):
        return False
    copies = _nonrepresentative_code_copies(_cache_root())
    return not copies or sha256(document.encode()).digest() not in copies


def keep_codeparrot_fit_logic(document, record):
    return _code_route(document, record, True)


def keep_codeparrot_other(document, record):
    return _code_route(document, record, False)


def _finemath_route(document, record, wants_fit):
    if not keep_finemath_provenance_v4(document, record):
        return False
    equals = document.count("=")
    if equals == 0:
        return not wants_fit
    lines = document.splitlines()
    if equals == 1:
        exact = any(_exact_outcome(line) for line in lines if "=" in line)
    else:
        outcomes = _exact_line_outcomes(lines)
        if _has_worked_pair(lines, outcomes):
            return False
        exact = bool(outcomes)
    return (exact and _fits_stock_row(document)) == wants_fit


def keep_finemath_fit_exact(document, record):
    return _finemath_route(document, record, True)


def keep_finemath_other(document, record):
    return _finemath_route(document, record, False)
