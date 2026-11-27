"""Elect equivalent cross-lane formatting copies from the pinned CodeParrot originals.

Run after the fixed tokenizer exists, before building the three CodeParrot
aliases. The generated receipt is metadata only; the stock builder always
receives and keeps an untouched approved original.
"""

import argparse
import ast
from collections import defaultdict
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import token
import tokenize

import pyarrow.parquet as pq

from nanochat.common import get_base_dir
from nanochat.datapipe import _doc_digest, sha256_file
from scripts import prepare_data
from scripts.data_audit.pretrain_filters import keep_codeparrot_source_v4
from scripts.data_audit.pretrain_quality import _has_local_example

FILENAME = 'catalog-pt-code-election.json'


def _typed_ast(text):
    return ast.dump(ast.parse(text, type_comments=True), include_attributes=False)


def ast_identity(text):
    """A full type-comment AST identity, including scope and literal values."""
    try:
        syntax = _typed_ast(text)
    except (SyntaxError, ValueError, RecursionError, OverflowError):
        return None
    return sha256(syntax.encode()).hexdigest()


_ROLES = {'illustrated': 0, 'fit': 1, 'residual': 2}


def _syntax_tokens(text):
    parts = []
    for t in tokenize.generate_tokens(StringIO(text).readline):
        if t.type == token.NL:
            continue
        value = '' if t.type in (token.NEWLINE, token.INDENT, token.DEDENT) else t.string
        parts.append((t.type, value))
    return parts


def _identity(payload):
    encoded = json.dumps(payload, ensure_ascii=True, separators=(',', ':')).encode()
    return sha256(encoded).hexdigest()


def _indentation_witness(text, tokens):
    # Only ASCII margins/blank lines may differ outside significant tokens.
    # Retain comments, all literal text (including multiline strings), and
    # NEWLINE/INDENT/DEDENT structure in the independent token stream.
    lines = [body for line in text.splitlines() if (body := line.strip(' \t'))]
    return _identity((lines, tokens))


def syntax_identity(text):
    """Keep scope, token text, comments, and all string whitespace."""
    try:
        return _identity((_typed_ast(text), _syntax_tokens(text)))
    except (SyntaxError, ValueError, RecursionError, OverflowError, tokenize.TokenError):
        return None


def _docs(path):
    with pq.ParquetFile(path) as file:
        for batch in file.iter_batches(columns=['content'], batch_size=256, use_threads=False):
            yield from batch.column(0).to_pylist()


def _norm_groups(paths):
    first = {}
    groups = {}
    for i, path in enumerate(paths):
        for j, text in enumerate(_docs(path)):
            if not text or not text.strip() or not keep_codeparrot_source_v4(text, {}):
                continue
            normal = _doc_digest(text)
            exact = sha256(text.encode()).digest()
            primary = first.setdefault(normal, (exact, i, j))
            if exact == primary[0]:
                continue
            group = groups.setdefault(normal, {primary[0]: primary[1:]})
            group.setdefault(exact, (i, j))
    return groups


def elect(paths):
    from catalog_pt_full_capacity import _fit_logic
    normal_groups = _norm_groups(paths)
    positions = defaultdict(dict)
    for key, variants in normal_groups.items():
        for exact, (index, row) in variants.items():
            positions[index][row] = (key, exact)
    candidates = defaultdict(list)
    malformed = defaultdict(list)
    for index, rows in positions.items():
        last = max(rows)
        for row, text in enumerate(_docs(paths[index])):
            if row in rows:
                normal, exact = rows[row]
                if sha256(text.encode()).digest() != exact:
                    raise ValueError(f'CodeParrot raw shard changed during election at {paths[index]}:{row}')
                entry = dict(index=index, row=row, exact_sha256=exact.hex())
                try:
                    syntax = _typed_ast(text)
                except TabError as error:
                    try:
                        witness = _indentation_witness(text, _syntax_tokens(text))
                    except (SyntaxError, ValueError, RecursionError, OverflowError, tokenize.TokenError):
                        pass
                    else:
                        malformed[normal].append((witness, dict(**entry, role='residual', tab_error_line=error.lineno)))
                except (SyntaxError, ValueError, RecursionError, OverflowError):
                    pass
                else:
                    role = 'illustrated' if _has_local_example(text) else 'fit' if _fit_logic(text) else 'residual'
                    try:
                        tokens = _syntax_tokens(text)
                    except (SyntaxError, ValueError, RecursionError, OverflowError, tokenize.TokenError):
                        lexical = witness = None
                    else:
                        lexical = _identity((syntax, tokens))
                        witness = _indentation_witness(text, tokens)
                    candidates[normal].append(
                        (sha256(syntax.encode()).hexdigest(), witness, dict(**entry, role=role, lexical_sha256=lexical))
                    )
            if row == last:
                break
    election = []
    indentation = []
    for normal, variants in sorted(normal_groups.items()):
        group = candidates[normal]
        if len(group) == len(variants):
            if len({syntax for syntax, _, _ in group}) != 1 or len({g['role'] for _, _, g in group}) < 2:
                continue
            # An inequivalent same-key original could otherwise shadow the
            # elected representative in stock's within-alias deduplication.
            ordered = sorted((g for _, _, g in group), key=lambda g: (_ROLES[g['role']], g['index'], g['row']))
            first = ordered[0]
            other_routes = [g for g in ordered[1:] if g['role'] != first['role']]
            election.append(dict(normal_sha1=normal.hex(), typed_ast_sha256=group[0][0],
                                 elected=first, other_copies=other_routes))
        elif len(group) == 1:
            syntax, witness, first = group[0]
            bad = malformed.get(normal, ())
            if (first['role'] == 'residual' or not witness or len(bad) + 1 != len(variants)
                    or any(key != witness for key, _ in bad)):
                continue
            indentation.append(dict(normal_sha1=normal.hex(), typed_ast_sha256=syntax,
                                    indentation_witness_sha256=witness, elected=first,
                                    other_copies=[g for _, g in sorted(bad, key=lambda r: (r[1]['index'], r[1]['row']))]))
    return dict(normalized_variant_groups=len(normal_groups), cross_route_equivalent=election,
                invalid_indentation_mates=indentation)


def build(lock_path, *, acquire=True, workers=4):
    base = Path(get_base_dir())
    lock = json.loads(lock_path.read_text())
    expected = lock['codeparrot_election_sha256']
    pins = lock['raw_inputs']['pretrain']['codeparrot']
    spec = {'registry': 'codeparrot', 'num_shards': len(pins)}
    if acquire:
        parts, _ = prepare_data.pretrain_parts('codeparrot', spec, workers)
        if [info['url'] for info, _ in parts] != [pin['url'] for pin in pins]:
            raise ValueError('Acquired CodeParrot URL order does not match the release lock')
    raw = base / 'raw/codeparrot--codeparrot-clean/default/train'
    paths = [raw / f'{i:05d}.parquet' for i in range(len(pins))]
    for path, pin in zip(paths, pins, strict=True):
        if sha256_file(path) != pin['sha256']:
            raise ValueError(f'CodeParrot raw pin mismatch at {path}')
    for name, key in (('tokenizer.pkl', 'tokenizer_sha256'), ('token_bytes.pt','token_bytes_sha256')):
        if sha256_file(base/'tokenizer'/name) != lock[key]:
            raise ValueError(f'Fixed tokenizer pin mismatch for {name}')
    result = {'raw_inputs': pins, 'tokenizer_sha256': lock['tokenizer_sha256'], **elect(paths)}
    payload = (json.dumps(result, indent=2) + '\n').encode('utf-8')
    if sha256(payload).hexdigest() != expected:
        raise ValueError('Generated CodeParrot election SHA-256 does not match the release lock')
    dest = base / FILENAME
    tmp = dest.with_suffix('.tmp')
    tmp.write_bytes(payload)
    tmp.replace(dest)
    print(f'{dest}: {len(result["cross_route_equivalent"])} equivalence elections', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release-lock', type=Path, default=Path('configs/data/focused.lock.json'))
    parser.add_argument('--num-workers',type=int,default=4)
    parser.add_argument('--offline',action='store_true',help='Use already acquired canonical raw inputs only')
    args = parser.parse_args()
    build(args.release_lock, acquire=not args.offline, workers=args.num_workers)
