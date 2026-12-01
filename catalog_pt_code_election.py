"""Elect equivalent cross-lane formatting copies from the pinned CodeParrot originals.

Run after the fixed tokenizer exists, before building the three CodeParrot
aliases. The generated receipt is metadata only; the stock builder always
receives and keeps an untouched approved original.
"""

import argparse
import ast
from bisect import bisect_left
from collections import defaultdict
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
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
_INVALID_SYNTAX = (SyntaxError, ValueError, RecursionError, OverflowError)
_INVALID_TOKENS = (*_INVALID_SYNTAX, tokenize.TokenError)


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
    # Eligibility is a property of the exact text. Only normalization collisions
    # can survive, so check the source filter once per distinct candidate later.
    for index, path in enumerate(paths):
        for row, text in enumerate(_docs(path)):
            if not text or text.isspace():
                continue
            normal = _doc_digest(text)
            exact = sha256(text.encode()).digest()
            primary = first.get(normal)
            if primary is None:
                first[normal] = (exact, index, row)
            elif exact != primary[0]:
                group = groups.get(normal)
                if group is None:
                    group = groups[normal] = {primary[0]: primary[1:]}
                group.setdefault(exact, (index, row))
    return groups


def _changed_row(path, row):
    return ValueError(f'CodeParrot raw shard changed during election at {path}:{row}')


def _selected_docs(path, rows):
    """Read sorted physical rows, without converting unselected text to Python."""
    with pq.ParquetFile(path) as file:
        groups, offsets = [], []
        start = skipped = target = 0
        for group in range(file.num_row_groups):
            end = start + file.metadata.row_group(group).num_rows
            stop = bisect_left(rows, end, target)
            if stop == target:
                skipped += end - start
            else:
                groups.append(group)
                offsets.extend(row - skipped for row in rows[target:stop])
                target = stop
                if target == len(rows):
                    break
            start = end
        if target != len(rows):
            raise _changed_row(path, rows[target])

        start = target = 0
        for batch in file.iter_batches(row_groups=groups, columns=['content'], batch_size=256, use_threads=False):
            end = start + batch.num_rows
            if offsets[target] < end:
                column = batch.column(0)
                while target < len(rows) and offsets[target] < end:
                    yield rows[target], column[offsets[target] - start].as_py()
                    target += 1
                if target == len(rows):
                    return
            start = end
        raise _changed_row(path, rows[target])


def _read_rows(paths, positions):
    for index, rows in positions.items():
        path = paths[index]
        for row, text in _selected_docs(path, sorted(rows)):
            exact, entry = rows[row]
            if text is None or sha256(text.encode()).digest() != exact:
                raise _changed_row(path, row)
            yield entry, text


def elect(paths):
    from catalog_pt_full_capacity import _fit_logic
    positions = defaultdict(dict)
    for normal, variants in _norm_groups(paths).items():
        for exact, (index, row) in variants.items():
            positions[index][row] = (exact, (normal, index, row, exact))
    eligible = defaultdict(int)
    candidates = defaultdict(list)
    malformed = defaultdict(list)
    for (normal, index, row, exact), text in _read_rows(paths, positions):
        if not keep_codeparrot_source_v4(text, {}):
            continue
        eligible[normal] += 1
        try:
            syntax = _typed_ast(text)
        except TabError as error:
            malformed[normal].append(dict(index=index, row=row, exact_sha256=exact.hex(),
                                          role='residual', tab_error_line=error.lineno))
        except _INVALID_SYNTAX:
            pass
        else:
            role = 'illustrated' if _has_local_example(text) else 'fit' if _fit_logic(text) else 'residual'
            candidates[normal].append((sha256(syntax.encode()).hexdigest(),
                                       dict(index=index, row=row, exact_sha256=exact.hex(), role=role)))
    del positions

    # Tokens are only needed for rows actually emitted and for potential tab-error
    # mates. Fetch their original bytes again rather than retaining candidate text.
    pending = defaultdict(dict)
    election, indentation = [], []
    for normal, count in sorted(eligible.items()):
        if count < 2:
            continue
        group = candidates.get(normal, ())
        witnesses = None
        if len(group) == count:
            if len({syntax for syntax, _ in group}) != 1 or len({g['role'] for _, g in group}) < 2:
                continue
            # An inequivalent same-key original could otherwise shadow the
            # elected representative in stock's within-alias deduplication.
            ordered = sorted((g for _, g in group), key=lambda g: (_ROLES[g['role']], g['index'], g['row']))
            first = ordered[0]
            others = [g for g in ordered[1:] if g['role'] != first['role']]
            election.append(dict(normal_sha1=normal.hex(), typed_ast_sha256=group[0][0],
                                 elected=first, other_copies=others))
        elif len(group) == 1:
            syntax, first = group[0]
            bad = malformed.get(normal, ())
            if first['role'] == 'residual' or len(bad) + 1 != count:
                continue
            others = sorted(bad, key=lambda g: (g['index'], g['row']))
            witnesses = set()
            indentation.append((normal, syntax, first, others, witnesses))
        else:
            continue
        for entry in (first, *others):
            pending[entry['index']][entry['row']] = (bytes.fromhex(entry['exact_sha256']), (entry, witnesses))

    for (entry, witnesses), text in _read_rows(paths, pending):
        try:
            tokens = _syntax_tokens(text)
        except _INVALID_TOKENS:
            tokens = None
        if 'tab_error_line' not in entry:
            entry['lexical_sha256'] = None if tokens is None else _identity((_typed_ast(text), tokens))
        if witnesses is not None:
            witnesses.add(None if tokens is None else _indentation_witness(text, tokens))

    confirmed = [
        dict(normal_sha1=normal.hex(), typed_ast_sha256=syntax, indentation_witness_sha256=next(iter(witnesses)),
             elected=first, other_copies=others)
        for normal, syntax, first, others, witnesses in indentation if len(witnesses) == 1 and None not in witnesses
    ]
    return dict(normalized_variant_groups=sum(count > 1 for count in eligible.values()),
                cross_route_equivalent=election, invalid_indentation_mates=confirmed)


def build(lock_path, *, acquire=True, workers=4, stage=False):
    base = Path(get_base_dir())
    dest = base / FILENAME
    if stage and (dest.exists() or dest.is_symlink()):
        raise FileExistsError(f'Use a new build cache; election already exists at {dest}')
    lock = json.loads(lock_path.read_text())
    pins = lock['raw_inputs']['pretrain']['codeparrot']
    if acquire:
        spec = {'registry': 'codeparrot', 'num_shards': len(pins)}
        parts, _ = prepare_data.pretrain_parts('codeparrot', spec, workers)
        if [info['url'] for info, _ in parts] != [pin['url'] for pin in pins]:
            raise ValueError('Acquired CodeParrot URL order does not match the release lock')
    raw = base / 'raw/codeparrot--codeparrot-clean/default/train'
    paths = [raw / f'{i:05d}.parquet' for i in range(len(pins))]
    for path, pin in zip(paths, pins):
        if sha256_file(path) != pin['sha256']:
            raise ValueError(f'CodeParrot raw pin mismatch at {path}')
    for name, key in (('tokenizer.pkl', 'tokenizer_sha256'), ('token_bytes.pt','token_bytes_sha256')):
        if sha256_file(base/'tokenizer'/name) != lock[key]:
            raise ValueError(f'Fixed tokenizer pin mismatch for {name}')
    result = {'raw_inputs': pins, 'tokenizer_sha256': lock['tokenizer_sha256'], **elect(paths)}
    payload = (json.dumps(result, indent=2) + '\n').encode('utf-8')
    digest = sha256(payload).hexdigest()
    if not stage and digest != lock['codeparrot_election_sha256']:
        raise ValueError('Generated CodeParrot election SHA-256 does not match the release lock')
    with TemporaryDirectory(dir=base) as directory:
        tmp = Path(directory) / FILENAME
        tmp.write_bytes(payload)
        if stage:
            dest.hardlink_to(tmp)
        else:
            tmp.replace(dest)
    if stage:
        print(f'{dest}: candidate SHA-256 {digest}', flush=True)
    else:
        print(f'{dest}: {len(result["cross_route_equivalent"])} equivalence elections', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release-lock', type=Path, default=Path('configs/data/focused.lock.json'))
    parser.add_argument('--num-workers',type=int,default=4)
    parser.add_argument('--offline',action='store_true',help='Use already acquired canonical raw inputs only')
    parser.add_argument('--stage', action='store_true',
                        help='Write a candidate election to a new cache, not a verified release')
    args = parser.parse_args()
    build(args.release_lock, acquire=not args.offline, workers=args.num_workers, stage=args.stage)
