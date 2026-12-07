"""Elect whole original FineWeb rows at the reviewed native lossless cutoff.

All inputs are local and pinned. ``preflight`` is a successful reviewed_pt_preflight
report; ``native`` is its independently reviewed BOS-prefix receipt. ``menu`` is
an independent before-scoring companion to that report, not a list of model
preferences. Its producer must recover stock built/raw lineage, same-rank group
lengths and exact BPE byte positions, verify protected/held content, enumerate
eligible neutral rotations and select the nearest eligible dose, and seal both
per-window and combined collateral budgets. The existing preflight does not
produce that lineage, and cached substitute aliases are not valid inputs.

The menu's ordered ``layouts`` contain [basename, [footer sizes...]] per alias.
Each atomic window names one rank/file/group and contains all stock rank-local
rows in that group. Row evidence contains only original digests, lineage and deterministic
witness commitments, metadata, and [BOS-inclusive token index, lo, hi, B/C/U]
for the union of changed text tokens, not text. The three arms are stock identity
and two sparse [destination, source] permutations. ``stock_host_crawls`` is the
whole-run paid text census [host, crawl, BPE] for touched hosts. ``requests``
links opaque blind queue IDs to original hashes; exact original text is read
only from that queue. The independent menu pin is authority for raw lineage,
witnesses, scope and caps. Locators, paid effects, memberships, dose and numeric
guards are checked here. Context collateral is bounded by changed original
coordinates through the rest of each affected packet; its independent replay
can distinguish equal literal contexts at those coordinates.

``check-menu`` checks real pivotal capacity and prices frozen requests before any
inference. ``support`` exposes exact adverse BPE cells, without text, to the
audit coordinator, not the blinded labelers. ``decide`` writes an offline result
that the trainer cannot load. ``elect`` reconciles the cost-bearing standard
build for either outcome. Only a winning challenger requires the independent
combined replay and compiles a trainer manifest. Independently calibrated
simultaneous errors must cover the exact adverse BPE support of every
comparison, including reuse, under the protocol pinned before scoring.
Calibration also accounts for independent auxiliary
FineWeb scoring calls. A digest binds evidence; it cannot make an
unreviewed input true. None of these commands run inference or build data.
"""

import argparse
from bisect import bisect_right
from collections import Counter
from hashlib import sha256
from heapq import heappush, heapreplace
import json
import math
from pathlib import Path
from random import Random
import re

from scripts.data_audit import qwen_selection_worker as worker
from scripts.data_audit import reviewed_pt_preflight as stock
from scripts.data_audit.qwen_fineweb_spans import MODE, parse_prompt

CHECKPOINT = "Qwen/Qwen4-35B-A3B-FP8"
REVISION = "4d35041fcd017a5608bd83bb65388757919d029c"
CASE_TYPE = "fineweb_span"
ARMS = ("stock", "neutral")
MENU_SCHEMA = "fineweb-native-cut-menu-v1"
CALIBRATION_SCHEMA = "fineweb-joint-error-v1"
REPLAY_SCHEMA = "fineweb-combined-replay-v1"
ELECTION_SCHEMA = "fineweb-election-v1"
IDENTITY_KEYS = {"id", "type", "mode", "row_sha256", "request_id", "run_id", "at_unix_ns", "event"}
USAGE_KEYS = {"prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens", "non_reasoning_completion_tokens"}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _fields(value, fields, label):
    _require(isinstance(value, dict) and value.keys() == fields, f"invalid {label} fields")


def _int(value, minimum=0):
    return type(value) is int and value >= minimum


def _hash(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _name(value):
    return isinstance(value, str) and bool(re.fullmatch(r"[A-Za-z0-9_.:-]{1,256}", value))


def _json(value):
    return (worker._json(value) + "\n").encode()


def _digest(data):
    return sha256(data).hexdigest()


def _pinned(path, pin, label):
    data = path.read_bytes()
    _require(_hash(pin) and _digest(data) == pin, f"{label} SHA-256 mismatch")
    return data


def _lines(data, label):
    _require(data.endswith(b"\n"), f"empty or unterminated {label}")
    return (line + b"\n" for line in data[:-1].split(b"\n"))


def _preflight(report, native, native_sha, menu):
    spec, _, pins, weights = stock._plan()
    _require(report.get("status") == "exact_for_pinned_native_receipt" and report.get("receipt_sha256") == native_sha
             and report.get("pins") == pins and report.get("weights") == weights,
             "not a successful reviewed native stock preflight")
    _require(native.get("basis") == stock.BASIS and native.get("pins") == pins, "native BOS-prefix provenance mismatch")
    sources = native["sources"]
    fingerprints = report["source_fingerprints"]
    _require(sources.keys() == fingerprints.keys() == menu["layouts"].keys() == spec.keys(),
             "native source aliases differ from the reviewed build")
    for name, source in sources.items():
        _require(set(source) >= {"fingerprint", "manifest_sha256", "layout_sha256", "prefix_sha256"}
                 and all(_hash(source[key]) for key in ("fingerprint", "manifest_sha256", "layout_sha256", "prefix_sha256"))
                 and source["fingerprint"] == fingerprints[name], "native source fingerprints disagree")

    run = menu["run"]
    geometry = report["geometry"]
    _fields(run, {"mixture", "data_seed", "world_size", "context", "device_batch_size",
                  "global_sequences_per_step", "num_iterations"}, "launch geometry")
    arm = menu["schedule"]
    _require(arm == stock.REFERENCE_ARM, "FineWeb scoring requires the approved reference schedule")
    _require(all(_int(run[k], 1) for k in run if k not in ("mixture", "data_seed"))
             and type(run["data_seed"]) is int, "invalid reviewed launch geometry")
    normalized = [[k, (float(v) / sum(map(float, weights[arm].values()))).hex()] for k, v in weights[arm].items()]
    world, batch, context = (run[k] for k in ("world_size", "device_batch_size", "context"))
    sequences = run["global_sequences_per_step"]
    _require(run["mixture"] == normalized and run["data_seed"] == geometry["data_seed"] == stock.SEED
             and world == geometry["world_size"] == stock.WORLD_SIZE
             and context == geometry["targets_per_packet_per_rank"] == stock.CONTEXT
             and batch == geometry["rows_per_rank_per_microbatch"]
             and sequences % (world * batch) == 0
             and run["num_iterations"] * sequences * context == geometry["paid_targets_global"] == stock.TARGETS
             and geometry["paid_packets_per_rank"] == stock.PAID_PACKETS,
             "run does not match exact reviewed native geometry")
    cuts = report["scheduled_targets_each_rank"][arm]
    _require(cuts["paid"].keys() == cuts["with_prefetch"].keys() == spec.keys()
             and all(_int(cuts["paid"][n], 1) and _int(cuts["with_prefetch"][n], cuts["paid"][n])
                     and cuts["paid"][n] % context == cuts["with_prefetch"][n] % context == 0 for n in spec)
             and sum(cuts["paid"].values()) == stock.PAID_PACKETS * context
             and sum(cuts["with_prefetch"].values()) == (stock.PAID_PACKETS + batch) * context
             and report["no_wrap"][arm]["paid"] is True and len(report["ranks"]) == world,
             "paid/prefetch charge or wrap differs from stock")
    for lanes in report["ranks"]:
        for name in spec:
            lane = lanes[name]
            scheduled = lane["arms"][arm]
            _require(scheduled["paid_targets"] == cuts["paid"][name] and type(scheduled["paid_wraps"]) is int
                     and scheduled["paid_wraps"] == 0 and lane["first_epoch_targets_before_wrap"] >= cuts["paid"][name]
                     and scheduled["targets_with_prefetch"] == cuts["with_prefetch"][name]
                     and _int(scheduled["wraps_with_prefetch"]), "rank stock lane disagrees with scheduled charge")
    layout = sha256()
    for name in weights[arm]:
        files = menu["layouts"][name]
        _require(isinstance(files, list) and bool(files), "missing native layout")
        last = ""
        for filename, groups in files:
            _require(_name(filename) and filename.endswith(".parquet") and filename > last
                     and isinstance(groups, list) and bool(groups) and all(_int(n, 1) for n in groups), "invalid native layout")
            layout.update(_json([name, filename, groups]))
            last = filename
        _require(stock._digest(files) == sources[name]["layout_sha256"], "native layout differs from BOS-prefix receipt")
    return cuts["paid"][stock.WEB], {"tokenizer_sha256": pins["tokenizer_sha256"],
                                   "parquet_layout_sha256": layout.hexdigest()}


def _group_slice(files, run, rank, file_idx, group_idx):
    def ordered(count, *key):
        order = list(range(count))
        Random(repr((run["data_seed"], stock.WEB, 1, *key))).shuffle(order)
        return order

    world = run["world_size"]
    row_phase = group_phase = 0
    for f in ordered(len(files), "files"):
        groups = files[f][1]
        for i, g in enumerate(ordered(len(groups), "groups", f)):
            if (f, g) == (file_idx, group_idx):
                if len(groups) < world:
                    return (rank - row_phase) % world, world, groups[g]
                _require((group_phase + i) % world == rank, "native cutoff group belongs to another rank")
                return 0, 1, groups[g]
            if len(groups) < world:
                row_phase = (row_phase + groups[g]) % world
        if len(groups) >= world:
            group_phase = (group_phase + len(groups)) % world
    raise ValueError("native cutoff group is outside the stock layout")


def _permutation(moves, size):
    _require(isinstance(moves, list) and len(moves) >= 2, "missing whole-row permutation")
    result = list(range(size))
    sources = set()
    previous = -1
    for dst, src in moves:
        _require(_int(dst, previous + 1) and dst < size and _int(src) and src < size and dst != src
                 and src not in sources, "invalid or repeated whole-row move")
        result[dst] = src
        sources.add(src)
        previous = dst
    first, last = moves[0][0], moves[-1][0] + 1
    destinations = {dst for dst, _ in moves}
    _require(destinations == sources, "whole-row moves are not a bijection")
    swap = len(moves) == 2
    pivot = result[first]
    rotate = (len(moves) == last - first and first < pivot < last
              and result[first:last] == [*range(pivot, last), *range(first, pivot)])
    _require(swap or rotate, "expected a single transposition or adjacent-block rotation")
    return result


def _paid(order, rows, origin, cutoff):
    """BOS-inclusive target intervals and absolute starts by original stock slot."""
    paid, spans = {}, []
    start = origin
    for index in order:
        lo, hi = max(start, 1), min(start + 1 + rows[index]["text_bpe"], cutoff + 1)
        if lo < hi:
            paid[index] = start, lo - start, hi - start
            spans.append((lo, hi, index, start))
        start += 1 + rows[index]["text_bpe"]
        if start > cutoff:
            break
    return paid, spans


def _only(left, right):
    """Each doc's paid interval is always a prefix, except the fixed initial BOS."""
    return {i: (max(lo, right.get(i, (0, 0, lo))[2]), hi)
            for i, (_, lo, hi) in left.items() if hi > right.get(i, (0, 0, lo))[2]}


def _membership(left, right):
    return {i for i, (_, lo, hi) in left.items() if max(lo, 1) < hi
            and (i not in right or max(right[i][1], 1) >= right[i][2])}


def _effects(left, right, rows, context, cutoff):
    paid_left, spans_left = left
    paid_right, spans_right = right
    gained, lost = _only(paid_left, paid_right), _only(paid_right, paid_left)
    size = sum(hi - lo for lo, hi in gained.values())
    _require(size == sum(hi - lo for lo, hi in lost.values()), "unequal paid target charge")
    _require(all(any(hi > max(lo, 1) for lo, hi in side.values()) for side in (gained, lost)),
             "comparison has no distinct two-sided paid text support")
    entered, exited = _membership(paid_left, paid_right), _membership(paid_right, paid_left)
    a = b = 0
    changed = []
    while a < len(spans_left) and b < len(spans_right):
        lo_a, hi_a, i, start_a = spans_left[a]
        lo_b, hi_b, j, start_b = spans_right[b]
        lo, hi = max(lo_a, lo_b), min(hi_a, hi_b)
        if lo < hi and (i, start_a) != (j, start_b):
            # Changed provenance may affect targets to the end of its packet,
            # even when coincidentally identical literal tokens make the bound loose.
            end = min(cutoff + 1, ((hi - 1) // context + 1) * context + 1)
            if changed and changed[-1][1] >= lo:
                changed[-1] = changed[-1][0], end
            else:
                changed.append((lo, end))
        a += hi_a <= hi_b
        b += hi_b <= hi_a
    for i, (start, lo, hi) in paid_right.items():
        if rows[i]["protected"]:
            _require(paid_left.get(i) == (start, lo, hi)
                     and not any(start + lo < end and begin < start + hi for begin, end in changed),
                     "protected original exposure or context changed")
    _require(not any(rows[i]["protected"] and i not in paid_right for i in paid_left),
             "protected original newly enters paid exposure")
    moved = sum(min(hi, paid_right[i][2]) - lo for i, (start, lo, hi) in paid_left.items()
                if i in paid_right and start != paid_right[i][0])
    return gained, lost, {"replacement_targets": size, "moved_common_targets": moved,
                          "affected_target_contexts": sum(hi - lo for lo, hi in changed),
                          "entered": sorted(rows[i]["text_sha256"] for i in entered),
                          "exited": sorted(rows[i]["text_sha256"] for i in exited),
                          "paid_diff_sha256": _digest(_json([gained, lost]))}


def _exposure(paid, rows):
    text, crawl = Counter(), Counter()
    for i, (_, lo, hi) in paid.items():
        row = rows[i]
        crawl[row["crawl"]] += hi - lo
        count = hi - max(lo, 1)
        if count:
            text[row["host"], row["crawl"]] += count
    return text, crawl


def _breadth(stock_pairs, delta):
    stock_hosts, change = Counter(), Counter()
    for (host, _), count in stock_pairs.items():
        stock_hosts[host] += count
    for (host, crawl), difference in delta.items():
        count = stock_pairs.get((host, crawl), 0)
        _require(not count or count + difference >= 1, "stock paid host/crawl pair would disappear")
        change[host] += difference
    _require(all(stock_hosts[host] + n >= min(8, stock_hosts[host]) for host, n in change.items()),
             "stock paid host would be thinned below its guard")


def _witnesses(row, required):
    tokens = row["tokens"]
    _require(isinstance(tokens, list) and [t[0] for t in tokens] == sorted(required),
             "BPE witnesses do not cover exactly the changed support")
    prev_i = prev_end = 0
    for i, lo, hi, label in tokens:
        _require(_int(i, 1) and i <= row["text_bpe"] and _int(lo, prev_end) and _int(hi, lo + 1)
                 and hi <= row["utf8_bytes"] and (i != 1 or lo == 0)
                 and (i != prev_i + 1 or lo == prev_end)
                 and (i != row["text_bpe"] or hi == row["utf8_bytes"])
                 and label in ("B", "C", "U"), "invalid or overlapping BPE byte offsets")
        prev_i, prev_end = i, hi
    _require(any(t[-1] != "U" for t in tokens) == _hash(row["witness_sha256"])
             and (row["witness_sha256"] is None or _hash(row["witness_sha256"])), "invalid deterministic B/C witness pin")


def _window(window, report, menu, cutoff, stock_pairs):
    _fields(window, {"id", "rank", "file", "group", "group_start", "rows", "challenger", "neutral",
                     "window_replay_sha256", "caps"}, "reviewed cutoff window")
    rank, f, g = (window[k] for k in ("rank", "file", "group"))
    run, rows = menu["run"], window["rows"]
    _require(_name(window["id"]) and _hash(window["window_replay_sha256"]) and _int(rank) and rank < run["world_size"]
             and _int(f) and _int(g) and _int(window["group_start"]) and isinstance(rows, list), "invalid cutoff locator")
    files = menu["layouts"][stock.WEB]
    first, stride, physical = _group_slice(files, run, rank, f, g)
    _require(len(rows) == len(range(first, physical, stride)), "incomplete stock rank-local cutoff group")
    hashes = set()
    for row in rows:
        _fields(row, {"text_sha256", "lineage_sha256", "witness_sha256", "text_bpe", "utf8_bytes", "host", "crawl",
                      "protected", "tokens"}, "native original")
        _require(_hash(row["text_sha256"]) and row["text_sha256"] not in hashes and _hash(row["lineage_sha256"])
                 and _int(row["text_bpe"], 1) and _int(row["utf8_bytes"], row["text_bpe"]) and _name(row["host"])
                 and _name(row["crawl"]) and type(row["protected"]) is bool, "invalid or repeated stock original")
        hashes.add(row["text_sha256"])
    origin = window["group_start"]
    _require(origin < cutoff + 1 < origin + sum(1 + row["text_bpe"] for row in rows),
             "candidate group does not straddle the native paid cutoff")
    lane = report["ranks"][rank][stock.WEB]["marginal_paid"]
    interval = lane["source_target_interval"]
    _require(len(interval) == 2 and interval[0] < interval[1] and cutoff in interval and bool(lane["spans"]),
             "cutoff has no independent stock span anchor")
    short = cutoff == interval[0]
    span = lane["spans"][0 if short else -1]
    physical_row = span["first_row" if short else "last_row"]
    ordinal, offset = divmod(physical_row - first, stride)
    anchor = span["first_token_offset" if short else "last_token_exclusive"]
    _require(span["epoch"] == 1 and span["file"] == files[f][0] and span["row_group"] == g
             and span["row_stride"] == stride and offset == 0 and 0 <= ordinal < len(rows)
             and _int(anchor, 0 if short else 1) and anchor <= rows[ordinal]["text_bpe"] + (not short)
             and origin + sum(1 + row["text_bpe"] for row in rows[:ordinal]) + anchor == cutoff + 1,
             "cutoff group disagrees with the pinned stock span")
    orders = {arm: _permutation(window[arm], len(rows)) for arm in ("challenger", "neutral")}
    _require(origin or all(order[0] == 0 for order in orders.values()), "cannot move the first input-only BOS")
    paid = {arm: _paid(order, rows, origin, cutoff) for arm, order in orders.items()}
    paid["stock"] = _paid(range(len(rows)), rows, origin, cutoff)
    effects, differences = {}, {}
    comparisons = (("challenger", "stock"), ("challenger", "neutral"), ("neutral", "stock"))
    for a, b in comparisons:
        gained, lost, effects[a, b] = _effects(paid[a], paid[b], rows, run["context"], cutoff)
        if (a, b) == ("challenger", "stock"):
            observed = effects[a, b]
            _require(observed["entered"] or observed["exited"], "no whole-original paid text membership change")
        differences[a, b] = {"gained": gained, "lost": lost}
    dose = effects["challenger", "stock"]["replacement_targets"]
    neutral = effects["neutral", "stock"]["replacement_targets"]
    _require(4 * dose <= 5 * neutral <= 6 * dose, "neutral is not a distinct near-dose comparator")
    cap_keys = {"moved_common_targets", "affected_target_contexts"}
    _fields(window["caps"], {f"{a}:{b}" for a, b in comparisons}, "predeclared window collateral caps")
    for (a, b), observed in effects.items():
        caps = window["caps"][f"{a}:{b}"]
        _fields(caps, cap_keys, "window collateral caps")
        _require(all(_int(caps[k], observed[k]) for k in cap_keys), "observed window collateral exceeds the reviewed cap")
    stock_text, stock_crawl = _exposure(paid["stock"][0], rows)
    deltas = {}
    for arm in orders:
        text, crawl = _exposure(paid[arm][0], rows)
        _require(crawl == stock_crawl, "changed per-crawl paid target charge")
        text.subtract(stock_text)
        _breadth(stock_pairs, text)
        deltas[arm] = text
    required = [set() for _ in rows]
    for comp in ARMS:
        for side in differences["challenger", comp].values():
            for i, (lo, hi) in side.items():
                required[i].update(range(max(lo, 1), hi))
    tokens = {}
    for i, row in enumerate(rows):
        _witnesses(row, required[i])
        if required[i]:
            tokens[row["text_sha256"]] = row
    group = {"rank": rank, "file": f, "group": g, "first": first, "stride": stride, "physical_rows": physical,
             "moves": [[dst, src, rows[src]["text_sha256"]] for dst, src in window["challenger"]]}
    return group, tokens, {(a, b): effects[a, b] for a, b in comparisons}, {
        comp: {side: [(rows[i]["text_sha256"], max(lo, 1), hi) for i, (lo, hi) in changes.items() if max(lo, 1) < hi]
               for side, changes in differences["challenger", comp].items()} for comp in ARMS
    }, stock_text, deltas, hashes


def _union(ranges):
    result = []
    for lo, hi in ranges:
        if result and result[-1][1] == lo:
            result[-1] = result[-1][0], hi
        else:
            result.append((lo, hi))
    return tuple(result)


def _queue(queue, menu, tokens):
    cases, originals = {}, set()
    requested = menu["requests"]
    _require(isinstance(requested, dict), "invalid frozen blind request map")
    for line in _lines(queue, "FineWeb queue"):
        q = worker._decode(line)
        _fields(q, worker.QUEUE_FIELDS, "FineWeb queue row")
        case_id = q["id"]
        _require(_name(case_id) and case_id not in cases and q["type"] == CASE_TYPE and q["mode"] == MODE
                 and _int(q["max_prompt_tokens"], 1) and _int(q["max_completion_tokens"], 1), "invalid FineWeb queue identity or cap")
        text, ranges = parse_prompt(q["prompt"])
        raw = text.encode("utf-8")
        digest = _digest(raw)
        _require(digest == requested.get(case_id) and digest in tokens and digest not in originals,
                 "queue has repeated, unbound or out-of-menu original")
        row = tokens[digest]
        _require(len(raw) == row["utf8_bytes"] and ranges == _union((lo, hi) for _, lo, hi, label in row["tokens"] if label == "U"),
                 "blind request ranges differ from the unresolved paid-token union")
        originals.add(digest)
        cases[case_id] = (q, _digest(line), digest, ranges)
    _require(cases.keys() == requested.keys(), "missing frozen blind request")
    return cases


def _price(cases, budget):
    fields = {"prefill_tokens_per_second", "completion_tokens_per_second", "request_overhead_ms", "fixed_overhead_ms",
              "auxiliary_wall_ms", "context_tokens", "wall_seconds", "concurrency_per_replica"}
    _fields(budget, fields, "projected price")
    _require(all(_int(budget[k], 1) for k in fields - {"auxiliary_wall_ms"}) and _int(budget["auxiliary_wall_ms"])
             and budget["context_tokens"] == 8192 and budget["wall_seconds"] <= worker.MAX_WALL_SECONDS
             and budget["concurrency_per_replica"] <= worker.MAX_CONCURRENCY_PER_REPLICA,
             "invalid reviewed scoring budget, context or concurrency")
    # Model the worker's single admission cursor, not four independent queues.
    # Service uses assumed per-request rates for the pinned concurrency. Charge
    # tokenization, dispatch and durable submit/terminal overhead separately,
    # serially, without claiming any overlap with model work.
    concurrency = budget["concurrency_per_replica"]
    pr, cr = budget["prefill_tokens_per_second"], budget["completion_tokens_per_second"]
    lanes = [[] for _ in range(4)]
    prompt = completion = head = drain = 0
    eligible = set()
    for index, (q, _, digest, _) in enumerate(cases.values()):
        p, c = q["max_prompt_tokens"], q["max_completion_tokens"]
        prompt += p
        completion += c
        pending = lanes[index % 4]
        duration = (1000 * p + pr - 1) // pr + (1000 * c + cr - 1) // cr
        if len(pending) == concurrency:
            head = max(head, pending[0])
            heapreplace(pending, head + duration)
        else:
            heappush(pending, head + duration)
        drain = max(drain, head + duration)
        if p + c <= budget["context_tokens"]:
            eligible.add(digest)
    overhead = len(cases) * budget["request_overhead_ms"]
    total = drain + overhead + budget["fixed_overhead_ms"] + budget["auxiliary_wall_ms"]
    _require(total <= budget["wall_seconds"] * 1000, "projected scoring wall budget exceeds reviewed limit")
    return {"reserved_prompt_tokens": prompt, "reserved_completion_tokens": completion,
            "projected_queue_service_ms": drain, "serialized_request_overhead_ms": overhead,
            "concurrency_per_replica": concurrency, "projected_wall_ms": total, "projected_h200_ms": 4 * total}, eligible


def _score(score, ranges):
    _fields(score, {"evidence"}, "normalized FineWeb score")
    evidence = score["evidence"]
    _require(isinstance(evidence, list) and bool(evidence), "empty normalized FineWeb score")
    i, previous, prev_label = 0, -1, None
    for lo, hi, label in evidence:
        _require(_int(lo, max(0, previous)) and _int(hi, lo + 1) and label in ("B", "C")
                 and not (previous == lo and prev_label == label), "malformed normalized FineWeb intervals")
        while i < len(ranges) and ranges[i][1] <= lo:
            i += 1
        _require(i < len(ranges) and ranges[i][0] <= lo and hi <= ranges[i][1], "normalized evidence is outside the blind request")
        previous, prev_label = hi, label
    return evidence


def _usage(value, reservation):
    if value is None:
        return False
    _fields(value, USAGE_KEYS, "worker usage")
    prompt, generated, total, reasoning, other = (value[k] for k in (
        "prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens", "non_reasoning_completion_tokens"))
    _require(_int(prompt, 1) and prompt <= reservation[0] and _int(generated) and generated <= reservation[1]
             and (total is None or _int(total)) and ((reasoning is None and other is None)
                                                    or (_int(reasoning) and _int(other) and reasoning + other == generated)),
             "worker usage exceeds reservation or has invalid counters")
    return prompt == reservation[0] and total == prompt + generated


def _worker_scores(receipt, cases, queue_sha, budget, price):
    lines = iter(_lines(receipt, "closed worker receipt"))
    header = worker._decode(next(lines))
    header_keys = {"event", "run_id", "at_unix_ns", "started_at_unix_ns", "started_at_boottime_ns", "boot_id"}
    manifest_keys = {"schema", "queue_sha256", "case_count", "checkpoint", "revision", "served_model", "endpoints",
                     "max_prompt_tokens", "max_completion_tokens", "wall_seconds", "request_timeout_seconds", "concurrency_per_replica"}
    _fields(header, header_keys | manifest_keys, "worker header")
    run_id = worker._digest({k: header[k] for k in manifest_keys})
    start = header["started_at_unix_ns"]
    _require((header["event"], header["schema"], header["queue_sha256"], header["run_id"]) == ("run", worker.SCHEMA, queue_sha, run_id)
             and (header["checkpoint"], header["revision"], header["served_model"]) == (CHECKPOINT, REVISION, f"{CHECKPOINT}@{REVISION}")
             and _int(header["case_count"], 1) and header["case_count"] == len(cases) and _int(start, 1) and start == header["at_unix_ns"]
             and _int(header["started_at_boottime_ns"], 1) and isinstance(header["boot_id"], str)
             and re.fullmatch(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", header["boot_id"])
             and _int(header["wall_seconds"], 1) and header["wall_seconds"] <= budget["wall_seconds"]
             and _int(header["request_timeout_seconds"], 1) and header["request_timeout_seconds"] <= header["wall_seconds"]
             and type(header["concurrency_per_replica"]) is int and header["concurrency_per_replica"] == budget["concurrency_per_replica"]
             and all(_int(header["max_" + k], price["reserved_" + k]) for k in ("prompt_tokens", "completion_tokens")),
             "worker header does not bind exact queue, scored model, or budget")
    endpoints = header["endpoints"]
    try:
        ports = {worker.urlsplit(worker._endpoint(item)).port for item in endpoints} if isinstance(endpoints, list) else set()
    except (argparse.ArgumentTypeError, AttributeError):
        ports = set()
    _require(len(ports) == 4 and len(endpoints) == 4, "invalid worker replica list")
    lanes = {case: endpoints[i % 4] for i, case in enumerate(cases)}
    pending, finished, scores = {}, set(), {}
    metered = [0, 0]
    unmetered = [0, 0]
    outcome = Counter()
    last = start
    deadline = start + header["wall_seconds"] * worker.NS
    result_keys = {"status", "reason", "score", "usage"}
    transport = {"response_identity", "invalid_usage", "transport", "interrupted"}
    unusable = {"invalid_response", "length", "completion_cap", "invalid_finish", "missing_reasoning_usage", "usage_mismatch", "invalid_reply"}
    for raw in lines:
        event = worker._decode(raw)
        _require(isinstance(event, dict) and isinstance(event.get("id"), str), "invalid worker event")
        ident, kind, now = (event.get(k) for k in ("id", "event", "at_unix_ns"))
        _require(ident in cases and ident not in finished and _int(now, last) and now <= deadline,
                 "unknown, repeated, or out-of-time worker event")
        last = now
        q, row_sha, original, ranges = cases[ident]
        _require((event.get("run_id"), event.get("request_id"), event.get("row_sha256"), event.get("type"), event.get("mode"))
                 == (run_id, worker._digest([run_id, ident, row_sha]), row_sha, CASE_TYPE, MODE), "worker case/request identity mismatch")
        pcap, ccap = q["max_prompt_tokens"], q["max_completion_tokens"]
        if kind == "submit":
            _fields(event, IDENTITY_KEYS | {"endpoint", "reserved_prompt_tokens", "reserved_completion_tokens", "prompt_tokens_sha256"}, "submission")
            p, c = event["reserved_prompt_tokens"], event["reserved_completion_tokens"]
            _require(ident not in pending and event["endpoint"] == lanes[ident] and _int(p, 1) and p <= pcap
                     and type(c) is int and c == ccap and p + c <= budget["context_tokens"] and _hash(event["prompt_tokens_sha256"]),
                     "invalid or duplicate worker reservation")
            pending[ident] = p, c
            continue
        _require(kind in ("skip", "complete"), "unexpected worker event")
        _fields(event, IDENTITY_KEYS | result_keys | ({"tokenized_prompt_tokens"} if kind == "skip" else set()), "terminal worker event")
        status, reason, score, usage = (event[k] for k in ("status", "reason", "score", "usage"))
        if kind == "skip":
            p = event["tokenized_prompt_tokens"]
            _require(ident not in pending and status == "unusable" and score is None and usage is None and _int(p, 1)
                     and ((reason == "prompt_cap" and p > pcap) or (reason == "context_cap" and p <= pcap and p + ccap > budget["context_tokens"])),
                     "invalid worker skip")
        else:
            _require(ident in pending, "terminal worker event has no durable submission")
            reserved = pending.pop(ident)
            usable = _usage(usage, reserved)
            if status in ("scored", "abstained"):
                _require(reason is None and usable and _int(usage["reasoning_tokens"])
                         and usage["reasoning_tokens"] < usage["completion_tokens"] < ccap,
                         "usable score lacks valid closed reasoning and token usage")
                if status == "scored":
                    scores[original] = _score(score, ranges)
                else:
                    _require(score is None, "abstention contains a score")
            else:
                _require(status == "unusable" and isinstance(reason, str) and score is None
                         and ((reason in transport and usage is None) or (reason in unusable and usage is not None)),
                         "invalid worker failure, deadline, or budget violation")
            if usable and reason != "usage_mismatch":
                metered[0] += usage["prompt_tokens"]
                metered[1] += usage["completion_tokens"]
            else:
                unmetered[0] += reserved[0]
                unmetered[1] += reserved[1]
        outcome[status] += 1
        finished.add(ident)
    _require(finished == cases.keys(), "worker receipt is missing terminal results")
    return scores, {"metered": metered, "unmetered_reserved": unmetered, "outcomes": dict(outcome)}


def _compare(changes, labels, adverse=False):
    counters = {side: Counter() for side in changes}
    support = []
    for side, ranges in changes.items():
        favorable = "B" if side == "gained" else "C"
        for doc, lo, hi in ranges:
            for i, label in labels[doc]:
                if lo <= i < hi:
                    key = favorable.lower() if label == "?" else label
                    counters[side][key] += 1
                    if adverse and key == favorable.lower():
                        support.append((side, doc, i, key))
    g, l = counters["gained"], counters["lost"]
    return (g["B"] - l["B"] + g["b"] - l["b"] - l["U"],
            l["C"] - g["C"] + l["c"] - g["c"] - g["U"], sorted(support))


def _passing(body, chrome, error=0):
    return body - error >= 1 and chrome - error >= 0


def _labels(tokens, evidence):
    res = {}
    for doc, row in tokens.items():
        spans = evidence.get(doc, ())
        starts = [lo for lo, _, _ in spans]
        labels = []
        for i, lo, hi, label in row["tokens"]:
            if label == "U" and starts:
                pos = bisect_right(starts, lo) - 1
                if pos >= 0 and hi <= spans[pos][1]:
                    label = spans[pos][2].lower()
            labels.append((i, label))
        res[doc] = labels
    return res


def _plan(args):
    artifacts = {key: _pinned(getattr(args, key), getattr(args, key + "_sha256"), key)
                 for key in ("preflight", "native", "menu", "queue")}
    report, native, menu = (worker._decode(artifacts[key]) for key in ("preflight", "native", "menu"))
    _fields(menu, {"schema", "preflight_sha256", "queue_sha256", "lineage_review_sha256", "run", "schedule", "layouts",
                   "calibration_protocol_sha256", "stock_host_crawls", "windows", "requests", "budget", "combined_caps"},
            "frozen native menu")
    _require(menu["schema"] == MENU_SCHEMA and menu["preflight_sha256"] == args.preflight_sha256
             and menu["queue_sha256"] == args.queue_sha256
             and all(_hash(menu[k]) for k in ("lineage_review_sha256", "calibration_protocol_sha256")),
             "menu is not bound to frozen native inputs and calibration protocol")
    cutoff, identity = _preflight(report, native, args.native_sha256, menu)
    pairs = {}
    for host, crawl, count in menu["stock_host_crawls"]:
        _require(_name(host) and _name(crawl) and _int(count, 1) and (host, crawl) not in pairs, "invalid stock host/crawl support")
        pairs[host, crawl] = count
    _require(sum(pairs.values()) <= cutoff * menu["run"]["world_size"], "host/crawl support exceeds total paid charge")
    _require(isinstance(menu["windows"], list) and bool(menu["windows"]), "no frozen cutoff windows")
    _fields(menu["combined_caps"], {"moved_common_targets", "affected_target_contexts"}, "combined collateral budget")
    _require(all(_int(v) for v in menu["combined_caps"].values()), "invalid combined collateral budget")
    windows, tokens, used_ranks, physical_originals, local_stock = {}, {}, set(), set(), Counter()
    for w in menu["windows"]:
        group, document_tokens, effects, diffs, exposure, deltas, hashes = _window(w, report, menu, cutoff, pairs)
        _require(w["id"] not in windows and group["rank"] not in used_ranks and physical_originals.isdisjoint(hashes),
                 "repeated rank cutoff, window, or original support")
        used_ranks.add(group["rank"])
        physical_originals.update(hashes)
        local_stock.update(exposure)
        tokens.update(document_tokens)
        windows[w["id"]] = group, effects, diffs, deltas
    _require(all(pairs.get(pair, 0) >= n for pair, n in local_stock.items()), "stock host/crawl census omits local paid text")
    cases = _queue(artifacts["queue"], menu, tokens)
    price, eligible = _price(cases, menu["budget"])
    unknown = _labels(tokens, {})
    optimistic = {doc: [(i, "?" if label == "U" and doc in eligible else label) for i, label in labels]
                  for doc, labels in unknown.items()}
    for _, _, diffs, _ in windows.values():
        _require(all(_passing(*_compare(v, optimistic)[:2]) for v in diffs.values())
                 and not all(_passing(*_compare(v, unknown)[:2]) for v in diffs.values()),
                 "frozen cut menu lacks cited, context-eligible score-pivotal membership")
    return menu, native, report, identity, pairs, windows, tokens, cases, price


def _calibrate(args, menu, support, costs):
    cal = worker._decode(_pinned(args.calibration, args.calibration_sha256, "independent calibration"))
    _fields(cal, {"schema", "menu_sha256", "queue_sha256", "worker_sha256", "protocol_sha256", "audit_evidence_sha256",
                  "joint_support_sha256", "upper_error_bpe", "cost"}, "joint calibration")
    _require((cal["schema"], cal["menu_sha256"], cal["queue_sha256"], cal["worker_sha256"], cal["joint_support_sha256"])
             == (CALIBRATION_SCHEMA, args.menu_sha256, args.queue_sha256, args.worker_sha256, _digest(_json(support)))
             and cal["protocol_sha256"] == menu["calibration_protocol_sha256"] and _hash(cal["audit_evidence_sha256"]),
             "calibration does not cover the actual joint adverse support")
    bounds = cal["upper_error_bpe"]
    _fields(bounds, support.keys(), "bundle calibration bounds")
    for window, comparisons in support.items():
        _fields(bounds[window], comparisons.keys(), "comparison calibration bounds")
        for arm, cells in comparisons.items():
            _require(_int(bounds[window][arm]) and bounds[window][arm] <= len(cells), "non-integer or impossible calibration bound")
    cost = cal["cost"]
    _fields(cost, {"active_params", "active_params_evidence_sha256", "deployment_sha256", "inventory_sha256", "auxiliary"},
            "FineWeb scoring accounting")
    _require(_int(cost["active_params"], 1) and all(_hash(cost[k]) for k in (
        "active_params_evidence_sha256", "deployment_sha256", "inventory_sha256")) and isinstance(cost["auxiliary"], list),
        "missing verified active-parameter count, deployment or call inventory")
    seen = {args.worker_sha256}
    other = [0, 0]
    for record in cost["auxiliary"]:
        _fields(record, {"receipt_sha256", "prompt_tokens_upper", "completion_tokens_upper"}, "auxiliary scoring charge")
        pin, p, c = (record[k] for k in ("receipt_sha256", "prompt_tokens_upper", "completion_tokens_upper"))
        _require(_hash(pin) and pin not in seen and _int(p, 1) and _int(c), "unmetered or repeated auxiliary scoring charge")
        seen.add(pin)
        other[0] += p
        other[1] += c
    _require(not cost["auxiliary"] or menu["budget"]["auxiliary_wall_ms"] > 0,
             "auxiliary scoring had no predeclared wall allowance")
    total = 2 * cost["active_params"] * (sum(costs["metered"]) + sum(costs["unmetered_reserved"]) + sum(other))
    return bounds, costs | {"auxiliary_upper": other, "active_params": cost["active_params"], "fineweb_data_flops": total}


def _observations(args, plan):
    menu, _, _, _, _, windows, tokens, cases, price = plan
    receipt = _pinned(args.worker, args.worker_sha256, "worker receipt")
    scores, costs = _worker_scores(receipt, cases, args.queue_sha256, menu["budget"], price)
    labels = _labels(tokens, scores)
    observations = {name: {arm: _compare(diffs[arm], labels, adverse=True) for arm in ARMS}
                    for name, (_, _, diffs, _) in windows.items()}
    support = {name: {arm: obs[arm][2] for arm in ARMS} for name, obs in observations.items()}
    return observations, support, costs


def _decide(args, plan, observations, support, costs):
    menu, _, _, _, pairs, windows, _, _, price = plan
    bounds, costs = _calibrate(args, menu, support, costs)
    groups, winners, decisions, paid_effects, cap_totals, host_delta = [], [], {}, {}, Counter(), Counter()
    for name, (group, effects, _, deltas) in windows.items():
        decisions[name] = comparisons = {}
        for arm in ARMS:
            body, chrome, _ = observations[name][arm]
            e = bounds[name][arm]
            comparisons[arm] = {"lower_body": body - e, "lower_chrome_removed": chrome - e, "upper_error_bpe": e}
        if all(_passing(obs["lower_body"], obs["lower_chrome_removed"]) for obs in comparisons.values()):
            groups.append(group)
            winners.append(name)
            paid_effects[name] = {arm: effects["challenger", arm] for arm in ARMS}
            for k in menu["combined_caps"]:
                cap_totals[k] += effects["challenger", "stock"][k]
            host_delta.update(deltas["challenger"])
    _breadth(pairs, host_delta)
    _require(all(cap_totals[k] <= cap for k, cap in menu["combined_caps"].items()), "combined collateral exceeds the frozen budget")
    groups.sort(key=lambda x: (x["rank"], x["file"], x["group"]))
    return {"schema": ELECTION_SCHEMA, "status": "challenger" if groups else "stock", "winners": sorted(winners), "groups": groups,
            "comparisons": decisions, "paid_effects": paid_effects, "collateral": dict(cap_totals), "price": price, "cost": costs,
            **{key + "_sha256": getattr(args, key + "_sha256") for key in ("preflight", "native", "menu", "queue", "worker", "calibration")}}


def _reconcile(args, plan, election):
    _, native, report, *_ = plan
    source = native["sources"][stock.WEB]
    old = worker._decode(_pinned(args.stock_manifest, source["manifest_sha256"], "stock FineWeb manifest"))
    final = worker._decode(_pinned(args.final_manifest, args.final_manifest_sha256, "final standard FineWeb manifest"))
    data_flops = election["cost"]["fineweb_data_flops"]
    _require(_int(data_flops, 1) and math.isfinite(float(data_flops)), "invalid reconciled FineWeb scoring FLOPs")
    final_spec, _, final_pins, _ = stock._plan(args.final_config)
    final_preflight = worker._decode(_pinned(args.final_preflight, args.final_preflight_sha256, "scored stock preflight"))
    fingerprints = {name: s["fingerprint"] for name, s in native["sources"].items()} | {stock.WEB: final["fingerprint"]}
    _require(final_spec[stock.WEB]["data_flops"] == data_flops and final["spec"] == final_spec[stock.WEB]
             and final_preflight.get("pins") == final_pins and _hash(final_preflight.get("receipt_sha256"))
             and final_preflight.get("source_fingerprints") == fingerprints
             and all(final_preflight.get(k) == report[k] for k in (
                 "status", "geometry", "weights", "scheduled_targets_each_rank", "no_wrap", "ranks")),
             "final reviewed preflight does not rebind the same stock replay with reconciled FineWeb FLOPs")
    for build in (old, final):
        _require((build["name"], build["kind"]) == (stock.WEB, "pretrain")
                 and all(_hash(o["content_sha256"]) for o in build["outputs"]), "not a standard FineWeb PT build manifest")
        # Match nanochat.datapipe's fingerprint of the standard spec and document contents.
        fingerprint = _digest(json.dumps({"spec": build["spec"], "version": build["pipeline_version"],
                                          "outputs": [(o["file"], o["content_sha256"]) for o in build["outputs"]]},
                                         sort_keys=True).encode())
        _require(build["fingerprint"] == fingerprint, "standard FineWeb build fingerprint mismatch")
    unchanged = {"name", "kind", "pipeline_version", "inputs", "counts", "train_chars", "decontamination"}
    _require(old["fingerprint"] == source["fingerprint"] and all(old[k] == final[k] for k in unchanged)
             and [(o["file"], o["content_sha256"]) for o in old["outputs"]] == [(o["file"], o["content_sha256"]) for o in final["outputs"]]
             and {k: v for k, v in old["spec"].items() if k != "data_flops"} == {k: v for k, v in final["spec"].items() if k != "data_flops"}
             and type(final["data_flops"]) is float and final["data_flops"] == float(data_flops),
             "final standard manifest does not preserve native contents or book reconciled FineWeb FLOPs")
    return fingerprints, data_flops


def _manifest(args, plan, election, election_sha, fingerprints, data_flops):
    menu, _, _, identity, *_ = plan
    replay = worker._decode(_pinned(args.combined_replay, args.combined_replay_sha256, "independent combined replay"))
    _fields(replay, {"schema", "menu_sha256", "election_sha256", "groups_sha256", "paid_effects_sha256", "collateral",
                     "native_evidence_sha256", "final_manifest_sha256", "final_preflight_sha256"}, "combined native replay")
    _require((replay["schema"], replay["menu_sha256"], replay["election_sha256"], replay["groups_sha256"], replay["paid_effects_sha256"])
             == (REPLAY_SCHEMA, args.menu_sha256, election_sha, _digest(_json(election["groups"])), _digest(_json(election["paid_effects"])))
             and replay["collateral"] == election["collateral"] and all(_int(v) for v in replay["collateral"].values())
             and (replay["final_manifest_sha256"], replay["final_preflight_sha256"])
             == (args.final_manifest_sha256, args.final_preflight_sha256) and _hash(replay["native_evidence_sha256"]),
             "combined native replay does not match the exact election, final build, groups, or paid effects")
    return {"schema": "nanochat-pt-order-v1", "run": menu["run"],
            "data": {"identity": identity, "fingerprints": fingerprints, "fineweb_data_flops": data_flops},
            "proof": {"preflight_sha256": args.preflight_sha256, "worker_sha256": args.worker_sha256,
                      "calibration_sha256": args.calibration_sha256, "election_sha256": election_sha,
                      "combined_replay_sha256": args.combined_replay_sha256}, "groups": election["groups"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("check-menu", "support", "decide", "elect"):
        p = sub.add_parser(command)
        required = ["preflight", "native", "menu", "queue"]
        if command != "check-menu":
            required.append("worker")
        if command in ("decide", "elect"):
            required.append("calibration")
        for artifact in required:
            p.add_argument(f"--{artifact}", type=Path, required=True)
            p.add_argument(f"--{artifact}-sha256", required=True)
        p.add_argument("--out-result", type=Path, required=True)
        if command == "elect":
            for artifact in ("stock-manifest", "final-manifest", "final-config", "final-preflight", "combined-replay", "out-manifest"):
                p.add_argument(f"--{artifact}", type=Path)
            for artifact in ("final-manifest", "final-preflight", "combined-replay"):
                p.add_argument(f"--{artifact}-sha256")
    args = parser.parse_args(argv)
    try:
        plan = _plan(args)
        manifest = None
        if args.command == "check-menu":
            result = {"status": "native_menu_checked_before_scoring", "menu_sha256": args.menu_sha256,
                      "queue_sha256": args.queue_sha256, "price": plan[-1]}
        else:
            observations, support, costs = _observations(args, plan)
            if args.command == "support":
                result = {"schema": "fineweb-adverse-support-v1", "menu_sha256": args.menu_sha256,
                          "queue_sha256": args.queue_sha256, "worker_sha256": args.worker_sha256,
                          "support": support, "joint_support_sha256": _digest(_json(support)), "worker_cost": costs}
            else:
                result = _decide(args, plan, observations, support, costs)
            if args.command == "elect":
                _require(all(getattr(args, key) is not None for key in (
                    "stock_manifest", "final_config", "final_manifest", "final_manifest_sha256",
                    "final_preflight", "final_preflight_sha256")),
                    "election needs the reconciled standard build and final preflight for either outcome")
                fingerprints, data_flops = _reconcile(args, plan, result)
                election_sha = _digest(_json(result))
                if result["groups"]:
                    _require(args.combined_replay is not None and args.combined_replay_sha256 is not None
                             and args.out_manifest is not None, "winning challenger needs the independent combined replay and order output")
                    manifest = _manifest(args, plan, result, election_sha, fingerprints, data_flops)
                result["finalization"] = {
                    "election_sha256": election_sha, "fineweb_fingerprint": fingerprints[stock.WEB],
                    "final_manifest_sha256": args.final_manifest_sha256, "final_preflight_sha256": args.final_preflight_sha256,
                }
        out = getattr(args, "out_manifest", None)
        _require(not args.out_result.exists() and (out is None or (not out.exists() and out.resolve() != args.out_result.resolve())),
                 "output files must be distinct and new")
        with args.out_result.open("xb") as handle:
            handle.write(_json(result))
        if manifest is not None:
            with out.open("xb") as handle:
                handle.write(_json(manifest))
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError, RecursionError) as exc:
        parser.exit(2, f"FineWeb selection rejected: {exc}\n")


if __name__ == "__main__":
    main()
