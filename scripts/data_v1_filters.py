"""Selection-only predicates for the data-v1 catalog build.

The stock builder still deduplicates, decontaminates and creates an alias-local
val split. The salted reservation below is separate: recover it from original
catalog conversations for an independent study, not from built val.jsonl files.
"""

import argparse
import ast
import builtins
import heapq
import json
import re
import symtable
import sys
import tokenize
from collections.abc import Iterable
from fractions import Fraction
from functools import cache
from hashlib import sha256
from io import StringIO
from pathlib import Path
from unicodedata import normalize

from nanochat.datapipe import doc_key
from tasks.eval_suite import render_mbpp_question, render_python_math_question

_ROOT = Path(__file__).resolve().parents[1]
_HOLDOUT_SALT = b"cs433:data-v1:external-sft:2026-12-03\0"
_HOLDOUT_CUTOFF = (1 << 64) // 20  # Reserve 5% of family buckets, not 5% of rows.
_PYTHON_MATH_PREFIX = render_python_math_question("")
_MBPP_TEST_MARKER = render_mbpp_question("", [])
_STAFF_EXCLUDE_FILE = _ROOT / "nanochat" / "rl_exclude.json"
_NUMBER_SLOT = re.compile(r"(?<!\w)(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\w)")
_SUBJECT = re.compile(r"\b([a-z]+)(?=\s+(?:has|had|owns|earned|bought|sold|spent|received|needs)\b)")
_WORD = re.compile(r"\b[a-z]+\b")
_PRONOUNS = frozenset({"he", "she", "it", "they", "you", "we", "who", "someone", "everyone"})


@cache
def _staff_exclusions():
    with _STAFF_EXCLUDE_FILE.open(encoding="utf-8") as stream:
        sources = json.load(stream)["sources"]
    # The catalog doc_key has no registry namespace: apply the staff union to all SFT aliases.
    return frozenset(key for keys in sources.values() for key in keys)


def problem_identity(prompt: str) -> str:
    """Normalized problem text independent of catalog wrappers, answers or alias names."""
    text = prompt.removeprefix(_PYTHON_MATH_PREFIX).partition(_MBPP_TEST_MARKER)[0]
    return " ".join(normalize("NFC", text).casefold().split())


def _family(question: str) -> str:
    if not _NUMBER_SLOT.search(question):
        return question
    # Only parameterize subjects in explicit quantity-clause surface forms.
    # Number the slots in order of introduction to preserve co-references.
    subjects = {}
    for match in _SUBJECT.finditer(question):
        subject = match[1]
        if subject not in _PRONOUNS and subject not in subjects:
            subjects[subject] = f"<actor{len(subjects)}>"
    if subjects:
        question = _WORD.sub(lambda match: subjects.get(match[0], match[0]), question)
    return _NUMBER_SLOT.sub("<number>", question)


def problem_family(prompt: str) -> str:
    """A lexical slot template, not general paraphrase or semantic clustering."""
    return _family(problem_identity(prompt))


def _prompts(document):
    return (message["content"] for message in document["messages"] if message["role"] == "user")


def _reserved(family: str) -> bool:
    digest = sha256(_HOLDOUT_SALT + family.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") < _HOLDOUT_CUTOFF


def _partition(document, key):
    if key in _staff_exclusions():
        return "staff_excluded"
    # All v1 sources have one user turn. The same check also works for auditing
    # multi-turn controls: no reserved user problem can enter a v1 candidate.
    return "holdout" if any(_reserved(problem_family(prompt)) for prompt in _prompts(document)) else "train"


def sft_partition(document: dict) -> str:
    """Decide staff exclusion, external reservation or build eligibility before any quality predicate."""
    return _partition(document, doc_key(document))


def verify_external_holdout(training: Iterable[dict], external: Iterable[dict]) -> dict[str, int]:
    """Reject known overlap with supplied training pools (include controls and any fixed RL used).

    This covers catalog-normalized document keys, problem text and lexical
    families of the rows actually supplied, not unscanned pools or PT mirrors.
    """
    exact_docs, problems, families = set(), set(), set()
    external_rows = train_rows = 0
    for document in external:
        key = doc_key(document)
        if _partition(document, key) != "holdout":
            raise ValueError("external row is not in the staff-cleared v1 reservation")
        external_rows += 1
        exact_docs.add(key)
        for prompt in _prompts(document):
            question = problem_identity(prompt)
            problems.add(question)
            families.add(_family(question))
    for document in training:
        train_rows += 1
        if doc_key(document) in exact_docs:
            raise ValueError("training row overlaps external holdout by document key")
        for prompt in _prompts(document):
            question = problem_identity(prompt)
            if question in problems:
                raise ValueError("training row overlaps external holdout by problem identity")
            if _family(question) in families:
                raise ValueError("training row overlaps external holdout by lexical family")
    if not external_rows or not train_rows:
        raise ValueError("holdout verification requires nonempty external and training pools")
    return {"train_rows": train_rows, "external_rows": external_rows,
            "external_problems": len(problems), "external_families": len(families)}


def keep_sft(document, _record):
    return sft_partition(document) == "train"


def _parse(source, mode="exec"):
    try:
        return ast.parse(source, mode=mode)
    except (SyntaxError, ValueError, RecursionError):
        return None


def keep_code_parse(document, _record):
    """Accept the current interpreter's AST grammar; do not execute imports or code."""
    return _parse(document) is not None


# A small common interpreter for exact decimal arithmetic. These limits bound
# Fraction size and recursion; unsupported expressions are not evidence of bad labels.
_DECIMAL = r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)"
_LITERAL = re.compile(rf"{_DECIMAL}(?:[eE][+-]?[0-9]{{1,2}})?")
_COMMA_NUMBER = re.compile(r"(?<![0-9,.])[0-9]{1,3}(?:,[0-9]{3})+(?![0-9,])")
_CALCULATOR_EXPR = re.compile(r"[0-9*+\-/.() ]{1,512}")
_CALCULATOR_RESULT = re.compile(rf"[+-]?{_DECIMAL}")
_EXACT_BITS = 512


class _NotExact(ValueError):
    pass


def _exact(node, lines, bindings, *, calculator=False, depth=0):
    if depth == 32:
        raise _NotExact
    match node:
        case ast.Constant(value=value) if type(value) is int:
            result = Fraction(value)
        case ast.Constant(value=value) if type(value) is float:
            spelling = lines[node.lineno - 1][node.col_offset:node.end_col_offset].decode("ascii").replace("_", "")
            if len(spelling) > 64 or not _LITERAL.fullmatch(spelling):
                raise _NotExact
            result = Fraction(spelling)
        case ast.Name(id=name) if name in bindings:
            return bindings[name]
        case ast.UnaryOp(op=ast.UAdd() | ast.USub(), operand=operand):
            result = _exact(operand, lines, bindings, calculator=calculator, depth=depth + 1)
            if isinstance(node.op, ast.USub):
                result = -result
        case ast.BinOp(left=left, op=op, right=right):
            a = _exact(left, lines, bindings, calculator=calculator, depth=depth + 1)
            b = _exact(right, lines, bindings, calculator=calculator, depth=depth + 1)
            match op:
                case ast.Add(): result = a + b
                case ast.Sub(): result = a - b
                case ast.Mult(): result = a * b
                case ast.Div(): result = a / b
                case ast.FloorDiv() if calculator: result = Fraction(a // b)
                case _: raise _NotExact
        case _:
            raise _NotExact
    if max(result.numerator.bit_length(), result.denominator.bit_length()) > _EXACT_BITS:
        raise _NotExact
    return result


def _ungroup_digits(text):
    return _COMMA_NUMBER.sub(lambda match: match[0].replace(",", ""), text.strip())


def _verified_call(expression, output):
    expression, output = _ungroup_digits(expression), _ungroup_digits(output)
    if not _CALCULATOR_EXPR.fullmatch(expression) or len(output) > 64 or not _CALCULATOR_RESULT.fullmatch(output):
        return False
    tree = _parse(expression, mode="eval")
    if tree is None:
        return False
    try:
        return _exact(tree.body, (expression.encode("ascii"),), {}, calculator=True) == Fraction(output)
    except (_NotExact, ZeroDivisionError):
        return False


def _short_trace(parts):
    count = 0
    pending = None
    for part in parts:
        kind, text = part["type"], part["text"]
        if pending is not None:
            if kind != "python_output" or not _verified_call(pending, text):
                return False
            pending = None
            count += 1
        elif kind == "python" and count < 2:
            pending = text
        elif kind != "text" or "<<" in text or ">>" in text:
            return False
    return pending is None and count in (1, 2)


def keep_gsm8k_short(document, record):
    return keep_sft(document, record) and _short_trace(document["messages"][1]["content"])


def keep_gsm8k_other(document, record):
    return keep_sft(document, record) and not _short_trace(document["messages"][1]["content"])


_FENCE = re.compile(r"```([^\r\n]*)\r?\n(.*?)```", re.DOTALL)


def _first_python(answer):
    if "```" not in answer:
        return answer
    block = _FENCE.search(answer)
    if block and block[1].strip().casefold() in {"", "py", "python"}:
        return block[2]
    return None


def _function_nodes(fn):
    """Traverse the function's own body, not returns in nested definitions."""
    stack = list(fn.body)
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            stack.extend(ast.iter_child_nodes(node))


def _has_numeric_return_shape(fn):
    seen = False
    for node in _function_nodes(fn):
        if isinstance(node, (ast.Yield, ast.YieldFrom)):
            return False
        if isinstance(node, ast.Return) and node.value is not None:
            if isinstance(node.value, ast.Constant):
                seen |= type(node.value.value) in (int, float)
            else:
                seen |= not isinstance(node.value, (ast.List, ast.Tuple, ast.Set, ast.Dict))
    return seen


def _tiny_entry(answer):
    source = _first_python(answer)
    tree = _parse(source) if source is not None else None
    if tree is None:
        return None
    entries = [stmt for stmt in tree.body if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
               and stmt.name == "solution"]
    if len(entries) != 1 or not isinstance(entries[0], ast.FunctionDef):
        return None
    fn = entries[0]
    args = fn.args
    if len(args.posonlyargs) + len(args.args) > len(args.defaults) or any(d is None for d in args.kw_defaults):
        return None
    if not _has_numeric_return_shape(fn):
        return None
    try:
        # ast.parse accepts non-compilable forms such as break outside a loop.
        # Compile the entire module, without running the resulting code.
        compile(tree, "<catalog>", "exec", dont_inherit=True)
    except (SyntaxError, ValueError, RecursionError):
        return None
    return source, len(tree.body) == 1, fn


def _tiny_shape(source, solution_only, fn):
    """Classify a format-valid solution; broader is unresolved, not incorrect or verified."""
    args = fn.args
    if not solution_only or fn.decorator_list or any((args.posonlyargs, args.args, args.kwonlyargs,
                                                    args.vararg, args.kwarg)):
        return "broader"
    # Straight-line local assignments and a final return. No code object is run.
    body = fn.body
    if isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]
    if not body or not isinstance(body[-1], ast.Return) or len(body) > 64:
        return "broader"
    lines = source.encode("utf-8").splitlines()
    bindings = {}
    try:
        for stmt in body[:-1]:
            if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                return "broader"
            bindings[stmt.targets[0].id] = _exact(stmt.value, lines, bindings)
        _exact(body[-1].value, lines, bindings)
    except (_NotExact, ZeroDivisionError):
        return "broader"
    return "linear"


def _tiny_eligible(document, record, shape=None):
    if not keep_sft(document, record):
        return False
    entry = _tiny_entry(document["messages"][1]["content"])
    return entry is not None and (shape is None or _tiny_shape(*entry) == shape)


def keep_tiny_random(document, record):
    return _tiny_eligible(document, record)


def keep_tiny_linear(document, record):
    return _tiny_eligible(document, record, "linear")


def keep_tiny_broader(document, record):
    return _tiny_eligible(document, record, "broader")


# Context 1024 inputs plus their final shifted target; course decoding budget
# 512 new tokens, including one token to stop.
_MAGICODER_TRAIN_POSITIONS = 1024 + 1
_MAGICODER_RESPONSE_POSITIONS = 512
_PROMPT_SIGNATURE = re.compile(r"\bdef\s+([A-Za-z_]\w*)[ \t]*(?=\()")
_PROMPT_ENTRY = re.compile(
    r"\b(?:function|method)(?:\s+(?:named|called))?\s+`([A-Za-z_]\w*)(\([^\r\n`]*\))?`"
)
_NAMED_ENTRY = re.compile(r"\b(?:function|method)\s+(?:named|called)\s+([A-Za-z_]\w*)", re.IGNORECASE)
_CLOSING_BRACKET = {"(": ")", "[": "]", "{": "}"}
_BUILTINS = frozenset(vars(builtins)) | {"__name__", "__doc__"}


@cache
def _magicoder_tokenizer():
    from nanochat.tokenizer import get_tokenizer

    return get_tokenizer()


def keep_magicoder_broad(document, record, *, tokenizer=None):
    """Shared, exact fixed-tokenizer fit before any static quality test."""
    if not keep_sft(document, record):
        return False
    if tokenizer is None:
        tokenizer = _magicoder_tokenizer()
    _, mask = tokenizer.render_conversation(document, max_tokens=_MAGICODER_TRAIN_POSITIONS + 1)
    # One extra rendered position detects truncation. The native mask for the
    # catalog's plain assistant string counts its text plus assistant_end.
    return len(mask) <= _MAGICODER_TRAIN_POSITIONS and sum(mask) <= _MAGICODER_RESPONSE_POSITIONS


def _parameter_shape(args):
    return (tuple(a.arg for a in args.posonlyargs), tuple(a.arg for a in args.args),
            tuple(ast.dump(d) for d in args.defaults), args.vararg and args.vararg.arg,
            tuple((a.arg, ast.dump(d) if d is not None else None) for a, d in zip(args.kwonlyargs, args.kw_defaults)),
            args.kwarg and args.kwarg.arg)


def _standalone(source, tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name.split(".", 1)[0] not in sys.stdlib_module_names for alias in node.names):
                return False
        elif isinstance(node, ast.ImportFrom) and (
            node.level or node.module.split(".", 1)[0] not in sys.stdlib_module_names
            or any(alias.name == "*" for alias in node.names)
        ):
            return False
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)) or isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else (node.target,)
            if all(isinstance(target, ast.Name) for target in targets):
                try:
                    ast.literal_eval(node.value)
                except (ValueError, TypeError, RecursionError):
                    pass
                else:
                    continue
        return False
    try:
        module = symtable.symtable(source, "<catalog>", "exec")
    except (SyntaxError, ValueError, RecursionError):
        return False
    bound = {s.get_name() for s in module.get_symbols()
             if s.is_assigned() or s.is_imported() or s.is_namespace()}
    global_names = _BUILTINS | bound
    tables = [module]
    while tables:
        table = tables.pop()
        if any(s.is_global() and s.is_referenced() and s.get_name() not in global_names for s in table.get_symbols()):
            return False
        tables.extend(table.get_children())
    return True

def _balanced_parameters(source):
    """Read through the outer ')' using Python token boundaries for strings and comments."""
    brackets = []
    try:
        for token in tokenize.generate_tokens(StringIO(source).readline):
            if token.type != tokenize.OP:
                continue
            closer = _CLOSING_BRACKET.get(token.string)
            if closer:
                brackets.append(closer)
            elif token.string in (")", "]", "}"):
                if not brackets or token.string != brackets.pop():
                    return None
                if not brackets:
                    row, column = token.end
                    if row == 1:
                        return source[:column]
                    lines = source.split("\n", row)
                    return "\n".join((*lines[:row - 1], lines[row - 1][:column]))
    except (tokenize.TokenError, SyntaxError):
        return None
    return None


def _prompt_signatures(question):
    yield from _PROMPT_ENTRY.findall(question)
    for match in _PROMPT_SIGNATURE.finditer(question):
        yield match[1], _balanced_parameters(question[match.end():])



def keep_magicoder_compact(document, record, *, tokenizer=None):
    if not keep_magicoder_broad(document, record, tokenizer=tokenizer):
        return False
    question, answer = (message["content"] for message in document["messages"])
    source = _first_python(answer)
    tree = _parse(source) if source is not None else None
    if tree is None:
        return False
    functions = {stmt.name: stmt for stmt in tree.body if isinstance(stmt, ast.FunctionDef)}
    if not functions:
        return False
    names = set(_NAMED_ENTRY.findall(question))
    for name, parameters in _prompt_signatures(question):
        if parameters is None:
            return False
        names.add(name)
        if not parameters:
            continue
        signature = _parse(f"def {name}{parameters}:\n    pass")
        if (name not in functions or signature is None
                or _parameter_shape(signature.body[0].args) != _parameter_shape(functions[name].args)):
            return False
    if names:
        if not names <= functions.keys():
            return False
    elif sum(not name.startswith("_") for name in functions) != 1:
        return False
    return _standalone(source, tree)


_EXPORT_SOURCES = ("gsm8k", "magicoder", "mbpp", "tinygsm")


def _holdout_roster(documents, limit, overlaps):
    """Hash-rank families, with one original per family, using O(limit) retained rows."""
    kept, heap = {}, []
    source_digest = sha256()
    counts = dict.fromkeys(("raw", "train", "staff_excluded", "holdout", "suite_overlap", "unselected", "selected"), 0)
    for ordinal, document in enumerate(documents):
        key = doc_key(document)
        source_digest.update(bytes.fromhex(key))
        counts["raw"] += 1
        partition = _partition(document, key)
        counts[partition] += 1
        if partition != "holdout":
            continue
        if overlaps(document):
            counts["suite_overlap"] += 1
            continue
        # These fixed formatters all emit one problem per conversation.
        family = problem_family(next(_prompts(document)))
        entry = (key, ordinal, document)
        if family in kept:
            if entry[:2] < kept[family][:2]:
                kept[family] = entry
            continue
        rank = -int.from_bytes(sha256(_HOLDOUT_SALT + b"panel\0" + family.encode()).digest(), "big")
        if len(heap) < limit:
            heapq.heappush(heap, (rank, family))
        elif (rank, family) > heap[0]:
            del kept[heapq.heapreplace(heap, (rank, family))[1]]
        else:
            continue
        kept[family] = entry
    counts["selected"] = len(kept)
    counts["unselected"] = counts["holdout"] - counts["suite_overlap"] - counts["selected"]
    return [kept[family][2] for _, family in sorted(heap, reverse=True)], counts, source_digest.hexdigest()


def _checked_training_rows(lanes, receipts):
    from nanochat.datapipe import source_root

    for kind, alias in lanes:
        if alias in {"", ".", ".."} or Path(alias).name != alias:
            raise ValueError(f"invalid {kind} alias: {alias!r}")
        root = Path(source_root(alias, kind))
        manifest = json.loads((root / "manifest.json").read_bytes())
        if manifest["kind"] != kind or manifest["name"] != alias:
            raise ValueError(f"manifest does not identify {kind}/{alias}")
        output, = (entry for entry in manifest["outputs"] if entry["file"] == "train.jsonl")
        rows, digest = 0, sha256()
        with (root / "train.jsonl").open("rb") as stream:
            for raw in stream:
                rows += 1
                digest.update(raw)
                yield json.loads(raw)
        checksum = digest.hexdigest()
        if rows != manifest["counts"]["train"] or checksum != output["content_sha256"]:
            raise ValueError(f"train.jsonl does not match manifest for {kind}/{alias}")
        receipts.append({"kind": kind, "alias": alias, "fingerprint": manifest["fingerprint"],
                         "rows": rows, "train_sha256": checksum})


def export_external_holdout(output: Path, sources, rows_per_source: int, lanes):
    """Materialize an unchanged, bounded evaluation roster, failing on training overlap.

    `lanes` must include all actual SFT/RL build aliases used by every compared
    arm. The full manifest-bound train files are audited; no leaky roster is
    exported or replaced by a pool-dependent selection. No PT overlap claim.
    """
    from nanochat.common import get_base_dir
    from nanochat.datapipe import (
        NGRAM,
        NGRAM_SHORT,
        doc_text,
        sha256_file,
        suite_signature,
    )
    from scripts.decontaminate import build_index, doc_hits
    from scripts.prepare_data import sft_parts
    from tasks.eval_suite import load_suite

    sources, lanes = sorted(set(sources)), sorted(set(lanes))
    if not sources or set(sources) - set(_EXPORT_SOURCES) or rows_per_source < 1 or not lanes:
        raise ValueError("use catalog v1 sources, a positive row limit, and all audited training lanes")
    target = output.resolve()
    if target.is_relative_to(_ROOT) or target.exists():
        raise ValueError("output must be a new directory outside the checkout")
    # Packaging copies this tree recursively. Check the intended path and
    # aliases that pass through the copied root before resolving elsewhere.
    tokenizer_dir = (Path(get_base_dir()) / "tokenizer").resolve()
    if target.is_relative_to(tokenizer_dir) or any(parent.resolve() == tokenizer_dir for parent in output.parents):
        raise ValueError("output must be outside the packaged tokenizer tree; use a diagnostics directory")
    output = target
    suite = str(_ROOT / "data" / "val")
    items = load_suite(suite)
    if not items:
        raise ValueError("released evaluation suite required for decontamination, not as roster input")
    index = build_index(items, NGRAM, NGRAM_SHORT)

    def overlaps(document):
        return bool(doc_hits(doc_text(document), index, NGRAM, NGRAM_SHORT))

    roster, source_receipts = {}, {}
    for source in sources:
        parts, to_doc = sft_parts(source, {"registry": source})
        documents = (to_doc(record) for _, reader in parts for record in reader())
        rows, counts, key_sha256 = _holdout_roster(documents, rows_per_source, overlaps)
        if not rows:
            raise ValueError(f"no eligible reserved originals for {source}")
        roster[source] = rows
        source_receipts[source] = {"counts": counts, "catalog_doc_keys_sha256": key_sha256}

    training = []
    proof = verify_external_holdout(_checked_training_rows(lanes, training),
                                    (doc for rows in roster.values() for doc in rows))
    receipt = {"format": "data-v1-external-sft-holdout", "salt_hex": _HOLDOUT_SALT.hex(),
               "family_hash_cutoff": _HOLDOUT_CUTOFF, "rows_per_source_limit": rows_per_source,
               "selection_sha256": sha256_file(__file__), "training": training, "verification": proof,
               "staff_exclude_sha256": sha256_file(_STAFF_EXCLUDE_FILE), "eval_suites": suite_signature([suite]),
               "sources": source_receipts}
    output.mkdir(parents=True)
    for source, rows in roster.items():
        path = output / f"{source}.jsonl"
        digest = sha256()
        with path.open("xb") as stream:
            for doc in rows:
                raw = (json.dumps(doc, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
                stream.write(raw)
                digest.update(raw)
        source_receipts[source].update(file=path.name, content_sha256=digest.hexdigest())
    with (output / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True)
        stream.write("\n")
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description="Export the separate data-v1 SFT diagnostic holdout.")
    parser.add_argument("--source", action="append", required=True, choices=_EXPORT_SOURCES)
    parser.add_argument("--rows-per-source", type=int, default=64)
    parser.add_argument("--train-sft", action="append", default=[], metavar="ALIAS",
                        help="include every SFT alias actually trained on, across all compared arms")
    parser.add_argument("--train-rl", action="append", default=[], metavar="ALIAS",
                        help="include every fixed RL alias actually trained on, when applicable")
    parser.add_argument("--out", type=Path, required=True, help="a new diagnostics directory outside the repository and tokenizer tree")
    args = parser.parse_args(argv)
    lanes = [(kind, alias) for kind, aliases in (("sft", args.train_sft), ("rl", args.train_rl)) for alias in aliases]
    try:
        receipt = export_external_holdout(args.out, args.source, args.rows_per_source, lanes)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(receipt["verification"], sort_keys=True))


if __name__ == "__main__":
    main()
