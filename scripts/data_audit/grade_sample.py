"""Sample unchanged catalog originals; never read built datasets or run selectors."""

import ast
from bisect import bisect_right
from collections import Counter, defaultdict, deque
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re
import warnings

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from nanochat.datapipe import sha256_file
from scripts import prepare_data

from . import sft
from .built import _catalog_declaration, _hash_string


# Representative quotas include the holdout, not just the discovery partition.
QUOTAS = {
    "fineweb": (13_000, 5_000), "finemath": (17_000, 13_000), "codeparrot": (10_000, 8_000),
    "tinygsm": (7_000, 5_000), "smoltalk": (5_000, 3_000), "metamathqa": (4_000, 2_000),
    "magicoder": (3_000, 2_000), "gsm8k": (1_500, 500), "mbpp": (474, 0),
}
_TAG = {"magicoder": "lang", "metamathqa": "type", "mbpp": "task_id"}
_LOCAL_FIELDS = {
    "fineweb": ("url", "language_score", "token_count"), "mbpp": ("task_id",),
    "magicoder": ("lang",), "metamathqa": ("type",), "smoltalk": ("source",),
}
_VIEWS = {"magicoder": "python", "codeparrot": "python", "metamathqa": "gsm8k_derived", "tinygsm": "python_math"}
_OPTIONAL_FIELDS = frozenset({"test_setup_code", "challenge_test_list", "original_question"})
_MAX_PROBE_CHARS = 64_000
_CANDIDATES_PER_TARGET = 6
_TARGET_GROUPS = ("suspected_defect", "broad_or_unverified", "content_signal")
_EQUATION = re.compile(r"^[ \t]*\$?([0-9 ()+*/.\-]{3,96})[ \t]*=[ \t]*(-?[0-9]{1,16}(?:\.[0-9]{1,12})?)\$?[ \t]*$", re.M)
_BOILERPLATE = re.compile(r"accept (?:all )?cookies|skip to (?:main )?content|enable javascript|all rights reserved", re.I)
_CALCULATOR = re.compile(r"<<([^<>]+)>>")
_UNIT_WORDS = re.compile(r"\b(?:hours?|minutes?|seconds?|days?|weeks?|dollars?|cents?|kilometers?|miles?|meters?|feet|inches|grams?|liters?|percent)\b", re.I)
_BRANCHES = (ast.If, ast.IfExp, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.comprehension, ast.Match)
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_CODE_EXAMPLE = re.compile(r"(?m)^\s*(?:>>>|assert\s|#\s*(?:example|expected output)\b)", re.I)


@dataclass(frozen=True)
class _Shard:
    path: Path
    target: Path
    split: str
    pin: dict


@dataclass(frozen=True)
class _Group:
    shard: _Shard
    parquet: pq.ParquetFile
    index: int
    physical_start: int
    start: int
    stop: int


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def _catalog_path(path):
    target = path.resolve()
    if target != path:
        # Never even open a redirected file in a recognizable protected catalog split.
        parts = target.parts
        for repo, subset, allowed, *_ in sft.CATALOG.values():
            repo_dir = repo.replace("/", "--")
            if any(parts[i:i + 2] == (repo_dir, subset) and parts[i + 2] not in allowed
                   for i in range(len(parts) - 3)):
                raise ValueError(f"pinned cache link redirects to an unapproved catalog split: {path}")
    return target


def _shard(path, split, pin):
    if not _hash_string(pin.get("sha256")):
        raise ValueError(f"invalid shard SHA-256 pin: {path}")
    target = _catalog_path(path)
    if not target.is_file():
        raise FileNotFoundError(f"missing pinned shard: {path}")
    if target.suffix != ".parquet" and not (target.parent.name == "blobs" and target.name == pin["sha256"]):
        raise ValueError(f"pinned shard link does not resolve to a parquet file or its named blob: {path}")
    return _Shard(path, target, split, pin)


def _verify_redirected_shard(shard, verified):
    key = shard.target, shard.pin["sha256"]
    if shard.target != shard.path and key not in verified:
        if sha256_file(shard.target) != shard.pin["sha256"]:
            raise ValueError(f"redirected shard SHA-256 differs from the lock: {shard.path}")
        verified.add(key)


def _pinned_sources(base, lock, config):
    inventory = lock["raw_inputs"]
    if set(inventory) != {"pretrain", "sft"} or set(config) - {"comment", "pretrain", "sft"}:
        raise ValueError("expected the recipe's pretrain and SFT registries")
    sources = {}
    for stage, registry in (("pretrain", prepare_data.SOURCES), ("sft", sft.CATALOG)):
        aliases = defaultdict(list)
        for alias, spec in config.get(stage, {}).items():
            source = spec["registry"]
            if source not in registry or source not in QUOTAS or set(spec) & {"files", "text_field"}:
                raise ValueError(f"{stage}/{alias}: not an approved registry declaration")
            aliases[source].append(spec)
        if not isinstance(inventory[stage], dict) or inventory[stage].keys() != aliases.keys():
            raise ValueError(f"{stage}: configured sampling sources must match raw lock registries")
        for source, specs in aliases.items():
            pins = inventory[stage][source]
            if stage == "pretrain":
                counts = [spec.get("num_shards") for spec in specs]
                if any(type(n) is not int or n < 1 for n in counts) or not isinstance(pins, list) or len(pins) != max(counts):
                    raise ValueError(f"{source}: expected one raw pin per shard of the largest configured prefix")
                catalog = registry[source]
                repo, view, split = catalog["repo"], catalog["config"], catalog["split"]
                declaration = _catalog_declaration(stage, source, {"registry": source, "num_shards": len(pins)}, pins)
                if declaration["status"] != "passed":
                    raise ValueError(f"{source}: {declaration['reason']}")
                directory = base / "raw" / repo.replace("/", "--") / view / split
                shards = [_shard(directory / f"{index:05d}.parquet", split, pin) for index, pin in enumerate(pins)]
                view = _VIEWS.get(source, view)
            else:
                repo, subset, splits, *_ = registry[source]
                view = _VIEWS.get(source, subset)
                if not isinstance(pins, dict) or set(pins) != set(splits):
                    raise ValueError(f"{source}: raw lock splits must be exactly {', '.join(splits)}")
                root = base / "task_data" / repo.replace("/", "--")
                shards = []
                for split in splits:
                    if source != "tinygsm":
                        manifest = root / subset / split / "manifest.json"
                        if _catalog_path(manifest).name != manifest.name:
                            raise ValueError(f"pinned cache manifest redirects to a different file: {manifest}")
                    split_pins = pins[split]
                    if not isinstance(split_pins, list) or not split_pins or any(not isinstance(pin, dict) for pin in split_pins):
                        raise ValueError(f"{source}/{split}: expected ordered shard pins")
                    paths = sft.locate_shards(base, source, split)
                    if [path.name for path in paths] != [pin.get("file") for pin in split_pins]:
                        raise ValueError(f"{source}/{split}: local shard roster differs from the lock")
                    shards.extend(_shard(path, split, pin) for path, pin in zip(paths, split_pins, strict=True))
            sources[source] = stage, repo, view, shards
    if not sources:
        raise ValueError("no sampling sources in the recipe")
    return sources


def _eligible(source, split, column):
    if source == "magicoder":
        return pc.equal(column, "python")
    if source == "metamathqa":
        return pc.starts_with(column, "GSM")
    low, high = (1, 10) if split == "prompt" else (511, 974)
    return pc.and_(pc.greater_equal(column, low), pc.less_equal(column, high))


def _groups(source, shards, stack, verified):
    tag = _TAG.get(source)
    groups = []
    total = raw_total = missing_tags = 0
    mbpp_ids = set()
    for shard in shards:
        if tag is not None:
            _verify_redirected_shard(shard, verified)
        parquet = stack.enter_context(pq.ParquetFile(shard.target))
        if tag is not None and tag not in parquet.schema_arrow.names:
            raise ValueError(f"{source}/{shard.split}: cannot determine eligible rows without {tag}")
        physical = 0
        for i in range(parquet.num_row_groups):
            raw_n = parquet.metadata.row_group(i).num_rows
            n = raw_n
            if tag is not None:
                column = parquet.read_row_group(i, columns=[tag]).column(tag)
                missing_tags += column.null_count
                mask = _eligible(source, shard.split, column)
                if source == "mbpp":
                    ids = column.filter(mask).to_pylist()
                    if len(set(ids)) != len(ids) or mbpp_ids.intersection(ids):
                        raise ValueError("duplicate MBPP task_id in pinned eligible splits")
                    mbpp_ids.update(ids)
                    n = len(ids)
                else:
                    n = pc.sum(pc.cast(mask, pa.int8())).as_py() or 0
            if n:
                groups.append(_Group(shard, parquet, i, physical, total, total + n))
            total += n
            physical += raw_n
        raw_total += physical
    return groups, total, raw_total, missing_tags


class _RawReader:
    """Map selected eligible coordinates back to raw rows, retaining one Arrow row group."""

    def __init__(self, source, groups, columns, verified):
        self.source, self.groups, self.columns = source, groups, columns
        self.verified = verified
        self.ends = [group.stop for group in groups]
        self.tag = _TAG.get(source)
        self.last = None

    def read(self, coordinates):
        by_group = defaultdict(list)
        for index in coordinates:
            by_group[bisect_right(self.ends, index)].append(index)
        for group_index, indices in by_group.items():
            group = self.groups[group_index]
            if self.last != group_index:
                _verify_redirected_shard(group.shard, self.verified)
                names = group.parquet.schema_arrow.names
                self.table = group.parquet.read_row_group(group.index, columns=[name for name in self.columns if name in names])
                self.eligible = (pc.indices_nonzero(_eligible(self.source, group.shard.split, self.table[self.tag]))
                                 if self.tag else None)
                self.last = group_index
            offsets = pa.array([index - group.start for index in indices], type=pa.int64())
            if self.eligible is not None:
                offsets = pc.take(self.eligible, offsets)
            for index, offset, row in zip(indices, offsets.to_pylist(), self.table.take(offsets).to_pylist(), strict=True):
                yield index, group.shard, group.physical_start + offset, row


def _fields(source, stage):
    if stage == "pretrain":
        return (prepare_data.SOURCES[source]["columns"][0],)
    fields = tuple(key for key in sft.RAW_FIELDS[source] if key not in _LOCAL_FIELDS.get(source, ()))
    return (*fields, "test_setup_code", "challenge_test_list") if source == "mbpp" else fields


def _holdout_key(source, row, digest):
    if source in ("gsm8k", "metamathqa"):
        parent = row.get("question" if source == "gsm8k" else "original_question")
        if isinstance(parent, str) and (parent := sft.normalized(parent)):
            return "gsm_parent", sha256(parent.encode()).hexdigest()
        if source == "metamathqa":
            # Without upstream family metadata use the content pair, not tag/locator fields.
            digest = sha256(_canonical([row.get("query"), row.get("response")])).hexdigest()
    return source, digest


def _close(left, right):
    return abs(left - right) <= max(1, abs(left)) / 10**9


def _pretrain_cues(source, document, row, cues, flags):
    if source == "fineweb":
        score, length = row.get("language_score"), row.get("token_count")
        cues["boilerplate_marker"] = bool(_BOILERPLATE.search(document[:1600]) or _BOILERPLATE.search(document[-800:]))
        if cues["boilerplate_marker"]:
            flags.add("boilerplate_marker")
        if isinstance(score, (int, float)) and score < 0.70:
            flags.add("low_language_confidence")
        if isinstance(length, int) and length < 100:
            return "broad_or_unverified/short_web_text"
        if isinstance(length, int) and length > 2000:
            return "broad_or_unverified/long_web_text"
        if isinstance(score, (int, float)) and score >= 0.98:
            return "content_signal/high_language_confidence"
        return "broad_or_unverified/web_text"
    if source == "finemath":
        outcomes = Counter()
        for match in _EQUATION.finditer(document):
            left, right = sft.arithmetic(match[1]), sft.number(match[2])
            if left is not None and right is not None:
                # Ordinary rounded decimals can be legitimate; use a loose review threshold.
                outcomes["agreement" if abs(left - right) <= max(1, abs(left)) / 10_000 else "disagreement"] += 1
        cues.update(equations_checked=outcomes.total(), equation_disagreements=outcomes["disagreement"],
                    math_notation=any(marker in document for marker in ("\\frac", "\\begin{", "$$", "√", "∫")))
        if outcomes["disagreement"]:
            flags.add("displayed_arithmetic_disagrees_candidate")
        if outcomes["agreement"] > 1:
            return "content_signal/multiple_arithmetic_steps"
        if outcomes["agreement"]:
            return "content_signal/checkable_arithmetic_step"
        return ("broad_or_unverified/symbolic_notation" if cues["math_notation"] else
                "broad_or_unverified/no_checked_equations")
    return _code_cues(source, document, "", None, cues, flags)


def _code_cues(source, code, problem, tests, cues, flags):
    if source == "magicoder":
        fences = code.count("```")
        cues["code_fence_markers"] = fences
        if fences:
            blocks = list(sft.PROMPT_FENCE.finditer(code))
            if len(blocks) != 1 or fences != 2:
                flags.add("multiple_code_blocks_candidate" if fences > 2 else "unisolated_python_fence_candidate")
                return "broad_or_unverified/nonstandalone_response"
            block = blocks[0]
            cues["prose_outside_code_fence"] = bool(code[:block.start()].strip() or code[block.end():].strip())
            code = block[1]
    cues["example_marker"] = bool(_CODE_EXAMPLE.search(code))
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, OverflowError):
        flags.add("python_parse_failure_candidate")
        return "broad_or_unverified/nonparseable_python"
    top_functions = {stmt.name: stmt for stmt in tree.body if isinstance(stmt, _FUNCTIONS)}
    cues.update(top_level_functions=len(top_functions), branches=sum(isinstance(node, _BRANCHES) for node in ast.walk(tree)))
    if source == "tinygsm":
        solution = top_functions.get("simple_math_problem") or top_functions.get("solution")
        if solution is None:
            flags.add("missing_solution_entrypoint_candidate")
        else:
            sft.check_solution_signature(solution, flags)
            if not any(isinstance(node, ast.Return) for node in ast.walk(solution)):
                flags.add("missing_explicit_return_candidate")
    elif source == "mbpp":
        cues["public_assertions"] = len(tests)
        expected = sft.prompt_entrypoints("\nYour code should pass this test:\n" + tests[0])
        if len(expected) == 1 and expected.isdisjoint(top_functions):
            flags.add("public_assertion_entrypoint_missing_candidate")
    elif source == "magicoder":
        expected = sft.magicoder_entrypoints(problem)
        if len(expected) == 1 and expected.isdisjoint(top_functions):
            flags.add("prompt_entrypoint_missing_candidate")
    if cues["example_marker"] or cues.get("public_assertions"):
        return "content_signal/python_with_example"
    if cues["branches"]:
        return "content_signal/branching_python"
    return "broad_or_unverified/straight_line_python" if top_functions else "broad_or_unverified/no_top_level_function"


def _math_cues(source, question, answer, row, cues, flags):
    cues["unit_terms"] = len({m[0].lower() for m in _UNIT_WORDS.finditer(question)})
    cues["answer_lines"] = len(answer.splitlines())
    markers = list(sft.FINAL_MARKER[source].finditer(answer))
    final = sft.number(markers[-1][1]) if markers else None
    cues["numeric_final"] = final is not None
    if not markers:
        flags.add("missing_explicit_answer_marker_candidate")
    elif len(markers) > 1:
        flags.add("multiple_explicit_answer_markers_candidate")
    if source == "gsm8k":
        calls = list(_CALCULATOR.finditer(answer))
        compared = 0
        if len(calls) != answer.count("<<") or len(calls) != answer.count(">>"):
            flags.add("unbalanced_calculator_markup_candidate")
        for match in calls:
            expression, _, shown = match[1].rpartition("=")
            computed, stated = sft.arithmetic(expression), sft.number(shown)
            if computed is not None and stated is not None:
                compared += 1
                if not _close(computed, stated):
                    flags.add("calculator_arithmetic_disagrees")
        cues.update(calculator_calls=len(calls), calculator_calls_checked=compared)
        if compared > 1:
            return "content_signal/multiple_checkable_calculator_steps"
        if compared:
            return "content_signal/checkable_calculator_step"
        if calls:
            return "broad_or_unverified/uncheckable_calculator_trace"
    else:
        gsm_labels = list(sft.FINAL_MARKER["gsm8k"].finditer(answer))
        if gsm_labels and final is not None and (alternate := sft.number(gsm_labels[-1][1])) is not None and final != alternate:
            flags.add("explicit_answer_markers_disagree")
        if cues["answer_lines"] >= 4 and final is not None:
            return "content_signal/multiline_numeric_solution"
        return f"broad_or_unverified/{row['type']}"
    return "broad_or_unverified/no_calculator_trace"


def _raw_evidence(source, payload, row, fields):
    cues = {"characters": sum(len(value) for value in payload.values() if isinstance(value, str))}
    flags = set()
    for name in fields:
        if name in _OPTIONAL_FIELDS:
            continue
        value = payload.get(name)
        expected_type = list if name in ("messages", "test_list") else str
        if not isinstance(value, expected_type) or not value or isinstance(value, str) and not value.strip():
            flags.add(f"missing_or_invalid_{name}")
    if tests := payload.get("test_list"):
        if isinstance(tests, list) and any(not isinstance(test, str) or not test.strip() for test in tests):
            flags.add("invalid_public_assertion_candidate")
    label = "broad_or_unverified/no_structural_probe"
    if not flags:
        if source == "smoltalk":
            messages = payload["messages"]
            sft.check_conversation(source, {"messages": messages}, sft.Scan(0, 0), flags, None, None)
            cues["turns"] = len(messages)
            cues["assistant_turns"] = sum(isinstance(m, dict) and m.get("role") == "assistant" for m in messages)
            cues["characters"] = sum(len(m["content"]) for m in messages if isinstance(m, dict)
                                     and isinstance(m.get("content"), str))
            if any(isinstance(m, dict) and isinstance(m.get("content"), str) and "```" in m["content"] for m in messages):
                label = "content_signal/code_fenced_chat"
            elif cues["assistant_turns"] > 1:
                label = "content_signal/multiturn_chat"
            else:
                label = "broad_or_unverified/single_exchange_chat"
        elif source != "fineweb" and cues["characters"] > _MAX_PROBE_CHARS:
            cues["bounded_probe_skipped"] = True
            label = "broad_or_unverified/large_document"
        elif source in prepare_data.SOURCES:
            label = _pretrain_cues(source, payload[fields[0]], row, cues, flags)
        elif source in ("gsm8k", "metamathqa"):
            label = _math_cues(source, payload[fields[0]], payload[fields[1]], row, cues, flags)
        else:
            label = _code_cues(source, payload[fields[1]], payload[fields[0]], payload.get("test_list"), cues, flags)
            if source == "tinygsm":
                cues["unit_terms"] = len({m[0].lower() for m in _UNIT_WORDS.finditer(payload["question"])})
    if flags:
        label = f"suspected_defect/{min(flags)}"
    return label, {"cues": cues, "flags": sorted(flags), "scope": "raw_row_cues_not_selector_or_grade"}


def _targeted(candidates, limit, rng):
    """Round-robin major groups and their observed sub-strata, breaking ties at random."""
    rng.shuffle(candidates)
    groups = {group: defaultdict(list) for group in _TARGET_GROUPS}
    for record in candidates:
        label = record["stratum"]
        groups[label.split("/", 1)[0]][label].append(record)
    # Shuffled input randomizes sub-stratum order; explicitly randomize major-group order too.
    queues = [deque(buckets.values()) for buckets in groups.values() if buckets]
    rng.shuffle(queues)
    active = deque(queues)
    for _ in range(limit):
        buckets = active.popleft()
        bucket = buckets.popleft()
        yield bucket.pop()
        if bucket:
            buckets.append(bucket)
        if buckets:
            active.append(buckets)


def _units(population, representative, targeted, source, seed):
    # Fixed disjoint coordinate units; a uniform window start and a uniform
    # draw inside it give first-order inclusion n/N without an IID assumption.
    units = min(128, max(1, representative // 32))
    for unit in range(units):
        start, stop = unit * population // units, (unit + 1) * population // units
        n = (unit + 1) * representative // units - unit * representative // units
        t = (unit + 1) * targeted // units - unit * targeted // units
        size = stop - start
        window = min(size, n + _CANDIDATES_PER_TARGET * t)
        rng = random.Random(f"grade-window-v1:{seed}:{source}:{start}:{stop}")
        offset = rng.randrange(size) if window < size else 0
        indices = [start + (offset + i) % size for i in range(window)]
        chosen = set(rng.sample(indices, n)) if n < window else set(indices)
        yield start, stop, t, sorted(indices), chosen, rng


def _sample_source(base, source, declaration, seed, scale):
    stage, repo, view, shards = declaration
    fields = _fields(source, stage)
    columns = (*fields, *_LOCAL_FIELDS.get(source, ()))
    census = source == "mbpp" and scale == 1
    qrep, qtarget = (max(1, round(n * scale)) if n else 0 for n in QUOTAS[source])
    with ExitStack() as stack:
        verified = set()
        groups, population, raw_population, missing_tags = _groups(source, shards, stack, verified)
        if not population:
            raise ValueError(f"{source}: no eligible rows in the pinned cache")
        if census and population != qrep:
            raise ValueError(f"MBPP census expected {qrep} eligible rows; found {population}")
        nrep = min(qrep, population)
        ntarget = min(qtarget, population - nrep)
        reader = _RawReader(source, groups, columns, verified)
        total_target = 0
        for start, stop, wanted, indices, chosen, rng in _units(population, nrep, ntarget, source, seed):
            representative, candidates = [], []
            excluded = 0
            for index, shard, offset, raw in reader.read(indices):
                payload = {field: raw[field] for field in fields if isinstance(raw.get(field), (str, list, dict))}
                digest = sha256(_canonical(payload)).hexdigest()
                scope, family = _holdout_key(source, raw, digest)
                reserved = not census and sha256(f"grade-holdout-v1:{seed}:{scope}:{family}".encode()).digest()[0] < 51
                is_representative = index in chosen
                if not is_representative and reserved:
                    excluded += 1
                    continue
                locator = {"repo": repo, "view": view, "split": shard.split, "path": shard.path.relative_to(base).as_posix(),
                           "shard_sha256": shard.pin["sha256"], "row_0_based": offset}
                if stage == "pretrain":
                    locator["catalog_url"] = shard.pin["url"]
                    locator["upstream_config"] = prepare_data.SOURCES[source]["config"]
                for key in _LOCAL_FIELDS.get(source, ()):
                    value = raw.get(key)
                    if value is not None and (not isinstance(value, float) or math.isfinite(value)):
                        locator[key] = value
                label, evidence = _raw_evidence(source, payload, raw, fields)
                identity = [source, locator["path"], shard.pin["sha256"], locator.get("catalog_url"), offset]
                record = {"id": sha256(_canonical(identity)).hexdigest(), "source": source,
                          "partition": "census" if census else "holdout" if reserved else "random" if is_representative else "targeted",
                          "fields": payload, "locator": locator, "stratum": label, "sha256": digest,
                          "holdout_family": family, "rule_evidence": evidence,
                          "sampling": {"shard_hash_status": "verified_redirect" if shard.target != shard.path
                                       else "declared_not_rehashed"}}
                (representative if is_representative else candidates).append(record)
            targeted = list(_targeted(candidates, min(wanted, len(candidates)), rng))
            total_target += len(targeted)
            metadata = {
                "design": "census" if census else "stratified_circular_window", "unit": f"{source}:{start}:{stop}",
                "source_population": population, "source_raw_population": raw_population, "source_missing_tags": missing_tags,
                "unit_population": stop - start, "window_population": len(indices),
                "unit_representative_n": len(representative), "unit_targeted_n": len(targeted),
                "unit_targeted_requested": wanted, "unit_target_excluded_holdout_family": excluded,
                "source_representative_requested": qrep, "source_targeted_requested": qtarget,
            }
            rng.shuffle(representative)
            for record in representative:
                record["sampling"].update(metadata)
                record["sampling"]["representative_inclusion_probability"] = len(representative) / (stop - start)
                yield record
            for record in targeted:
                record["sampling"].update(metadata)
                yield record
        if nrep < qrep or total_target < qtarget:
            warnings.warn(f"{source}: sampled {nrep}/{qrep} representative and {total_target}/{qtarget} targeted rows "
                          "from the eligible population and bounded target windows", stacklevel=2)


def iter_sample(base: Path, lock_path: Path, config_path: Path, *, seed: int, scale: float = 1.0) -> Iterator[dict]:
    """Yield locally annotated originals from the pinned cache.

    Representative rows have equal inclusion probability within each unit, before
    the independent family-hash holdout. The window clusters observations; targeted
    rows are diagnostic, not prevalence data. Redirected shards are rehashed
    before reading row data (including projected eligibility columns), not for
    metadata-only use; ordinary shards rely on the pinned cache roster. Hash-rank
    or interleave by source, partition and raw stratum rather than taking a prefix.
    """
    if not math.isfinite(scale) or not 0 < scale <= 1:
        raise ValueError("sampling scale must be in (0, 1]")
    base = base.resolve(strict=True)
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    # The historical build config pin covers selectors and annotations too. Here
    # only the catalog registries and raw extent must agree with the locked inputs.
    config = json.loads(config_path.read_text(encoding="utf-8"))
    sources = _pinned_sources(base, lock, config)
    for source in QUOTAS:
        if source in sources:
            yield from _sample_source(base, source, sources[source], seed, scale)
