import hashlib
import json
from pathlib import Path
from typing import ClassVar

import pyarrow as pa
import pytest

from nanochat.pt_order import load_pt_order_manifest
from scripts.data_audit import qwen_fineweb_selection as election
from scripts.data_audit import qwen_selection_worker as worker
from scripts.data_audit import reviewed_pt_preflight as stock
from scripts.data_audit.qwen_fineweb_spans import make_prompt


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def digest(value):
    return hashlib.sha256(value).hexdigest()


class Cut:
    texts = ("shop", "Body!", "menu", "wait")
    window = "sealed-cutoff"
    cut_arm = stock.REFERENCE_ARM
    byte_offsets = ((0, 1, 2, 3, 4), (0, 2, 3, 4, 5), (0, 1, 2, 3, 4), (0, 1, 2, 3, 4))
    token_ranges = ((1, 5), (1, 5), (1, 5))
    paid_in_group = 5
    challenger: ClassVar[list[list[int]]] = [[0, 1], [1, 0]]
    neutral: ClassVar[list[list[int]]] = [[0, 2], [2, 0]]

    def __init__(self, tmp, monkeypatch):
        self.tmp = tmp
        self.args = {}
        self.spec, _, self.pins, weights = stock._plan()
        world = stock.WORLD_SIZE
        context, packets = 8, 512
        monkeypatch.setattr(stock, "CONTEXT", context)
        monkeypatch.setattr(stock, "PAID_PACKETS", packets)
        monkeypatch.setattr(stock, "TARGETS", world * context * packets)
        run = {"mixture": [[n, (float(w) / 100).hex()] for n, w in weights[self.cut_arm].items()],
               "data_seed": stock.SEED, "world_size": world, "context": context, "device_batch_size": 1,
               "global_sequences_per_step": world, "num_iterations": packets}
        cuts = {arm: stock._cuts(share, packets, 1, context) for arm, share in weights.items()}
        cutoff = cuts[self.cut_arm]["paid"][stock.WEB]
        shorter = cuts[stock.COMPARISON_ARM]["paid"][stock.WEB]
        assert shorter < cutoff
        self.origin = cutoff + 1 - self.paid_in_group
        offsets = self.byte_offsets or tuple(tuple(range(len(text) + 1)) for text in self.texts)
        anchor_slot, anchor_offset = 0, self.paid_in_group
        while anchor_offset > len(offsets[anchor_slot]):
            anchor_offset -= len(offsets[anchor_slot])
            anchor_slot += 1
        # Random.shuffle is the loader's convention; the small fixture's group sizes
        # are in physical order, independent of which order happens to be emitted.
        from nanochat.dataloader import _ordered_indices
        self.cut_group = _ordered_indices(2, stock.SEED, stock.WEB, 1, "groups", 0)[-1]
        parts = [world, world]
        parts[self.cut_group] = len(self.texts) * world
        fname = "train_00000.parquet"
        self.layouts = {n: [[fname, parts if n == stock.WEB else [world]]] for n in self.spec}
        self.stock_manifest = self.build_manifest(self.spec[stock.WEB], 0)
        self.write("stock-manifest", self.stock_manifest)
        self.fingerprints = {n: digest(n.encode()) for n in self.spec} | {stock.WEB: self.stock_manifest["fingerprint"]}
        self.write("native", {"basis": stock.BASIS, "pins": self.pins, "sources": {
            n: {"fingerprint": self.fingerprints[n], "layout_sha256": stock._digest(self.layouts[n]), "prefix_sha256": digest(f"prefix:{n}".encode()),
                "manifest_sha256": self.args["native-stock-manifest-sha256"] if n == stock.WEB else digest(f"manifest:{n}".encode())}
            for n in self.spec}})
        rankings = []
        for rank in range(world):
            lanes = {}
            for name in self.spec:
                lanes[name] = {"first_epoch_targets_before_wrap": self.origin + sum(map(len, offsets)) - 1
                               if name == stock.WEB else packets * context,
                               "arms": {arm: {"paid_targets": c["paid"][name], "paid_wraps": 0,
                                                "targets_with_prefetch": c["with_prefetch"][name], "wraps_with_prefetch": 0}
                                        for arm, c in cuts.items()}}
            lanes[stock.WEB]["marginal_paid"] = {"source_target_interval": [shorter, cutoff], "spans": [{
                "epoch": 1, "file": fname, "row_group": self.cut_group, "row_stride": world,
                "last_row": rank + anchor_slot * world, "last_token_exclusive": anchor_offset,
            }]}
            rankings.append(lanes)
        self.preflight = {"status": "exact_for_pinned_native_receipt", "receipt_sha256": self.args["native-sha256"],
                          "pins": self.pins, "weights": weights, "scheduled_targets_each_rank": cuts,
                          "source_fingerprints": self.fingerprints, "ranks": rankings,
                          "no_wrap": {arm: {"paid": True, "with_prefetch": True} for arm in weights},
                          "geometry": {"paid_targets_global": stock.TARGETS, "paid_packets_per_rank": packets,
                                       "data_seed": stock.SEED, "world_size": world, "targets_per_packet_per_rank": context,
                                       "rows_per_rank_per_microbatch": 1}}
        self.write("preflight", self.preflight)
        self.hashes = [digest(text.encode()) for text in self.texts]
        self.cases = [
            {"id": f"case-{i}", "prompt": make_prompt(self.texts[i], [[offsets[i][lo - 1], offsets[i][hi - 1]]]),
             "type": election.CASE_TYPE, "mode": election.MODE, "max_prompt_tokens": 20, "max_completion_tokens": 7}
            for i, (lo, hi) in enumerate(self.token_ranges)
        ]
        self.queue_rows = [encoded(q) for q in self.cases]
        self.write("queue", b"".join(self.queue_rows))
        rows = []
        for i, text in enumerate(self.texts):
            starts = offsets[i]
            indices = range(*self.token_ranges[i]) if i < len(self.token_ranges) else ()
            rows.append({"text_sha256": self.hashes[i], "lineage_sha256": digest(f"original:{i}".encode()),
                         "witness_sha256": None, "text_bpe": len(starts) - 1, "utf8_bytes": len(text), "host": "same.example",
                         "crawl": "CC-MAIN", "protected": False,
                         "tokens": [[j, starts[j - 1], starts[j], "U"] for j in indices]})
        cap = {"moved_common_targets": self.paid_in_group, "affected_target_contexts": self.paid_in_group}
        self.menu = {"schema": election.MENU_SCHEMA, "preflight_sha256": self.args["preflight-sha256"],
                     "queue_sha256": self.args["queue-sha256"], "lineage_review_sha256": digest(b"fixture review"),
                     "calibration_protocol_sha256": digest(b"fixture protocol"),
                     "run": run, "schedule": self.cut_arm, "layouts": self.layouts,
                     "stock_host_crawls": [["same.example", "CC-MAIN", 17]],
                     "windows": [{"id": self.window, "rank": 0, "file": 0, "group": self.cut_group, "group_start": self.origin,
                                  "rows": rows, "challenger": self.challenger, "neutral": self.neutral,
                                  "window_replay_sha256": digest(b"fixture replay"),
                                  "caps": {cmp: cap for cmp in ("challenger:stock", "challenger:neutral", "neutral:stock")}}],
                     "requests": {q["id"]: self.hashes[i] for i, q in enumerate(self.cases)}, "combined_caps": cap,
                     "budget": {"context_tokens": 8192, "prefill_tokens_per_second": 2000, "completion_tokens_per_second": 200,
                                "request_overhead_ms": 100, "fixed_overhead_ms": 1000, "auxiliary_wall_ms": 1000,
                                "wall_seconds": 600, "concurrency_per_replica": 1}}
        self.write("menu", self.menu)

    def build_manifest(self, spec, flops):
        outputs = [{"file": self.layouts[stock.WEB][0][0], "bytes": 17, "content_sha256": digest(b"same train bytes")},
                   {"file": "val_00000.parquet", "bytes": 17, "content_sha256": digest(b"same holdout bytes")}]
        fingerprint = digest(json.dumps({"spec": spec, "version": "1.1",
                                         "outputs": [(o["file"], o["content_sha256"]) for o in outputs]}, sort_keys=True).encode())
        return {"name": stock.WEB, "kind": "pretrain", "spec": spec, "data_flops": float(flops), "pipeline_version": "1.1",
                "inputs": [], "outputs": outputs, "counts": {"train": 40}, "train_chars": 160,
                "decontamination": {"ngram": 13, "ngram_short": 8}, "fingerprint": fingerprint}

    def write(self, name, value):
        data = value if isinstance(value, bytes) else encoded(value)
        file = self.tmp / (name + ".json")
        file.write_bytes(data)
        self.args[name] = file
        if name == "stock-manifest":
            self.args["native-stock-manifest-sha256"] = digest(data)
        elif name != "final-config":
            self.args[name + "-sha256"] = digest(data)
        return digest(data)

    def receipt(self, replies, *, duplicate=False, concurrency=1):
        """Fixture terminal states: evidence list, None abstention, or unusable reason."""
        endpoints = [f"http://127.0.0.1:{9300 + i}" for i in range(4)]
        run = {"schema": worker.SCHEMA, "queue_sha256": self.args["queue-sha256"], "case_count": len(self.cases),
               "checkpoint": election.CHECKPOINT, "revision": election.REVISION,
               "served_model": f"{election.CHECKPOINT}@{election.REVISION}", "endpoints": endpoints,
               "max_prompt_tokens": 60, "max_completion_tokens": 21, "wall_seconds": 600,
               "request_timeout_seconds": 30, "concurrency_per_replica": concurrency}
        run_id = worker._digest(run)
        lines = [run | {"event": "run", "run_id": run_id, "started_at_unix_ns": 1, "at_unix_ns": 1,
                        "started_at_boottime_ns": 1, "boot_id": "00000000-0000-0000-0000-000000000001"}]
        terminals = []
        for i, (q, raw, reply) in enumerate(zip(self.cases, self.queue_rows, replies)):
            row_sha = digest(raw)
            ident = {"id": q["id"], "type": q["type"], "mode": q["mode"], "row_sha256": row_sha,
                     "request_id": worker._digest([run_id, q["id"], row_sha]), "run_id": run_id}
            if reply == "prompt_cap":
                lines.append(ident | {"event": "skip", "status": "unusable", "reason": "prompt_cap", "score": None,
                                      "tokenized_prompt_tokens": 21, "usage": None})
                continue
            lines.append(ident | {"event": "submit", "endpoint": endpoints[i], "reserved_prompt_tokens": 10,
                                  "reserved_completion_tokens": 7, "prompt_tokens_sha256": digest(f"prompt:{i}".encode())})
            usage = {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12, "reasoning_tokens": 1,
                     "non_reasoning_completion_tokens": 1}
            status = "unusable" if isinstance(reply, str) else "abstained" if reply is None else "scored"
            terminals.append(ident | {"event": "complete", "status": status, "reason": reply if status == "unusable" else None,
                                      "score": {"evidence": reply} if status == "scored" else None,
                                      "usage": None if reply == "interrupted" else usage})
        lines.extend(terminals)
        if duplicate:
            lines.append(terminals[-1])
        for timestamp, event in enumerate(lines, 1):
            event["at_unix_ns"] = timestamp
        self.write("worker", b"".join(map(encoded, lines)))

    def calibrate(self, *, errors=(0, 0), wrong_support=False):
        support = self.run("support", "actual-adverse-cells")
        assert not any(json.dumps(text) in json.dumps(support) for text in self.texts)
        self.write("calibration", {"schema": election.CALIBRATION_SCHEMA, "menu_sha256": self.args["menu-sha256"],
                                   "queue_sha256": self.args["queue-sha256"], "worker_sha256": self.args["worker-sha256"],
                                   "joint_support_sha256": digest(b"irrelevant controls") if wrong_support else support["joint_support_sha256"],
                                   "protocol_sha256": digest(b"fixture protocol"), "audit_evidence_sha256": digest(b"fixture audit"),
                                   "upper_error_bpe": {self.window: dict(zip(election.ARMS, errors))},
                                   "cost": {"active_params": 123, "active_params_evidence_sha256": digest(b"fixture params"),
                                            "deployment_sha256": digest(b"fixture deployment"), "inventory_sha256": digest(b"fixture inventory"),
                                            "auxiliary": [{"receipt_sha256": digest(b"auxiliary probe"),
                                                           "prompt_tokens_upper": 3, "completion_tokens_upper": 2}]}})
        return support["support"][self.window]

    def final_replay(self, decision, *, wrong_election=False, wrong_flops=False):
        flops = decision["cost"]["fineweb_data_flops"]
        config = self.spec | {stock.WEB: self.spec[stock.WEB] | {"data_flops": flops}}
        self.write("final-config", json.dumps({"pretrain": config}).encode())
        final = self.build_manifest(config[stock.WEB], flops + wrong_flops)
        final_pin = self.write("final-manifest", final)
        _, _, pins, _ = stock._plan(self.args["final-config"])
        final_report = self.preflight | {"pins": pins, "receipt_sha256": digest(b"final native prefix receipt"),
                                         "source_fingerprints": self.fingerprints | {stock.WEB: final["fingerprint"]}}
        report_pin = self.write("final-preflight", final_report)
        if decision["groups"]:
            self.write("combined-replay", {"schema": election.REPLAY_SCHEMA, "menu_sha256": self.args["menu-sha256"],
                                           "election_sha256": digest(b"different election") if wrong_election else digest(encoded(decision)),
                                           "groups_sha256": digest(encoded(decision["groups"])), "collateral": decision["collateral"],
                                           "paid_effects_sha256": digest(encoded(decision["paid_effects"])),
                                           "final_preflight_sha256": report_pin, "native_evidence_sha256": digest(b"combined native evidence"),
                                           "final_manifest_sha256": final_pin})
        return final

    def run(self, command, suffix, *, output_manifest=False):
        required = ("menu", "native", "preflight", "queue")
        if command != "check-menu":
            required += ("worker",)
        if command in ("decide", "elect"):
            required += ("calibration",)
        out = self.tmp / f"{suffix}.json"
        args = [command, "--out-result", str(out)]
        for name in required:
            args.extend([f"--{name}", str(self.args[name]), f"--{name}-sha256", self.args[name + "-sha256"]])
        if output_manifest:
            args.extend(["--out-manifest", str(self.tmp / f"{suffix}.order.json")])
        if command == "elect":
            final = ("stock-manifest", "final-manifest", "final-manifest-sha256", "final-config", "final-preflight",
                     "final-preflight-sha256", "combined-replay", "combined-replay-sha256")
            for name in final:
                if name in self.args:
                    args.extend([f"--{name}", str(self.args[name])])
        election.main(args)
        return json.loads(out.read_bytes())


@pytest.fixture
def cut(tmp_path, monkeypatch):
    return Cut(tmp_path, monkeypatch)


FAVORABLE = ([[0, 4, "C"]], [[0, 5, "B"]], [[0, 4, "C"]])


def _whole_line_replies(cut, labels):
    return [worker._scoring_value(worker.Case(**q, row_sha256=digest(raw)),
                                  json.dumps({"e": [[0, 0, label, ""]]}))["evidence"]
            for q, raw, label in zip(cut.cases, cut.queue_rows, labels, strict=True)]


@pytest.mark.parametrize("exit_only", [False, True])
def test_cut_changes_one_original_membership_while_retaining_trimmed_text(tmp_path, monkeypatch, exit_only):
    class PartialCut(Cut):
        byte_offsets = None
        paid_in_group = 10
        texts = ("nav", "stock-tail", "add", "wait") if exit_only else ("stock-tail", "add", "nav", "wait")
        token_ranges = ((1, 4), (6, 10), (1, 4)) if exit_only else ((6, 10), (1, 4), (1, 4))
        neutral = [[0, 2], [2, 0]] if exit_only else [[0, 2], [1, 0], [2, 1]]

    fixture = PartialCut(tmp_path, monkeypatch)
    fixture.receipt(_whole_line_replies(fixture, "CBC"))
    fixture.calibrate()
    decision = fixture.run("decide", "decision")
    paid = decision["paid_effects"][fixture.window]["stock"]
    assert (paid["entered"], paid["exited"]) == (([], [fixture.hashes[0]]) if exit_only else ([fixture.hashes[1]], []))
    assert paid["moved_common_targets"] == 6
    assert decision["comparisons"][fixture.window]["stock"]["lower_body"] == (4 if exit_only else 3)


class SharedRosterCut(Cut):
    texts = ("stockmenu", "story", "links", "wait")
    byte_offsets = None
    token_ranges = ((1, 10), (1, 6), (1, 6))
    paid_in_group = 10
    challenger: ClassVar[list[list[int]]] = [[0, 1], [1, 2], [2, 0]]


def test_shared_roster_neutral_has_distinct_paid_tails(tmp_path, monkeypatch):
    cut = SharedRosterCut(tmp_path, monkeypatch)
    cut.receipt(_whole_line_replies(cut, "CBC"))
    cut.calibrate()
    decision = cut.run("decide", "decision")
    paid = decision["paid_effects"][cut.window]
    assert paid["stock"]["entered"] == sorted(cut.hashes[1:3])
    assert paid["stock"]["exited"] == [cut.hashes[0]]
    assert paid["neutral"]["entered"] == paid["neutral"]["exited"] == []
    assert paid["neutral"]["replacement_targets"] == 2
    assert decision["comparisons"][cut.window]["neutral"] == {
        "lower_body": 2, "lower_chrome_removed": 2, "upper_error_bpe": 0,
    }


def test_neutral_reorder_of_identical_paid_tokens_is_rejected(tmp_path, monkeypatch, capsys):
    class EqualPaidCut(SharedRosterCut):
        texts = ("stockmenu++", "story", "links", "wait")
        token_ranges = ((1, 12), (1, 6), (1, 6))
        paid_in_group = 12

    cut = EqualPaidCut(tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match="2"):
        cut.run("check-menu", "rejected")
    assert "comparison has no distinct two-sided paid text support" in capsys.readouterr().err


@pytest.mark.parametrize("concurrency,service_ms", [(1, 200), (2, 100)])
def test_forecast_charges_round_robin_head_of_line_and_serial_events(concurrency, service_ms):
    # Lane 0's first call lasts 100ms. At concurrency one, the fifth case
    # cannot start until t=100; lane 1 is idle at t=2 but its second 100ms
    # call (case six) still cannot be admitted until the fifth is admitted.
    cases = {i: ({"max_prompt_tokens": p, "max_completion_tokens": 1}, None, str(i), None)
             for i, p in enumerate((99, 1, 1, 1, 1, 99))}
    budget = {"context_tokens": 8192, "prefill_tokens_per_second": 1000, "completion_tokens_per_second": 1000,
              "request_overhead_ms": 7, "fixed_overhead_ms": 3, "auxiliary_wall_ms": 5, "wall_seconds": 1,
              "concurrency_per_replica": concurrency}
    forecast, _ = election._price(cases, budget)
    assert forecast["projected_queue_service_ms"] == service_ms
    assert forecast["projected_wall_ms"] == service_ms + 50
    assert forecast["projected_h200_ms"] == 4 * (service_ms + 50)


def test_positive_selection_swaps_originals_through_real_loader(cut):
    cut.receipt(FAVORABLE)
    support = cut.calibrate(errors=(3, 3))
    received = cut.run("decide", "decision")
    assert received["comparisons"][cut.window] == {
        "stock": {"lower_body": 1, "lower_chrome_removed": 1, "upper_error_bpe": 3},
        "neutral": {"lower_body": 1, "lower_chrome_removed": 1, "upper_error_bpe": 3},
    }
    assert len(set(map(tuple, support["stock"])) & set(map(tuple, support["neutral"]))) == 4
    assert received["paid_effects"][cut.window]["stock"]["entered"] == [cut.hashes[1]]
    assert received["paid_effects"][cut.window]["stock"]["exited"] == [cut.hashes[0]]
    final = cut.final_replay(received)
    activated = cut.run("elect", "activated", output_manifest=True)
    path = cut.tmp / "activated.order.json"
    manifest = json.loads(path.read_bytes())
    run = cut.menu["run"]
    mixture = [(n, float.fromhex(w)) for n, w in run["mixture"]]
    identity = {"tokenizer_sha256": cut.pins["tokenizer_sha256"], "parquet_layout_sha256": digest(b"".join(
        encoded([n, basename, rows]) for n, _ in mixture for basename, rows in cut.layouts[n]))}
    order = load_pt_order_manifest(
        path, digest(path.read_bytes()), mixture=mixture, source_paths={n: (Path(cut.layouts[n][0][0]),) for n, _ in mixture},
        file_rows=[cut.layouts[stock.WEB][0][1]], ordered_identity=identity,
        fingerprints=cut.fingerprints | {stock.WEB: final["fingerprint"]}, fineweb_data_flops=2 * 123 * (36 + 5),
        **{key: run[key] for key in ("data_seed", "world_size", "context", "device_batch_size", "num_iterations")},
    )
    order.validate_batch_size(run["global_sequences_per_step"])
    assert activated["status"] == "challenger"
    assert manifest["data"]["fineweb_data_flops"] == 2 * 123 * (36 + 5)
    assert all(text not in path.read_text() for text in cut.texts)
    group = order.for_group(0, 0, cut.cut_group)
    world = run["world_size"]
    physical = pa.array([text if rank == 0 else f"other{slot}:{rank}" for slot, text in enumerate(cut.texts) for rank in range(world)])
    assert group.apply(physical, row_start=0, geometry=(0, 1, 0, 0, 0, world, len(physical))).to_pylist() == [
        cut.texts[i] for i in (1, 0, 2, 3)
    ]


def test_comparison_mixture_cannot_supply_the_production_scoring_cutoff(cut, capsys):
    cut.menu["schedule"] = stock.COMPARISON_ARM
    cut.menu["run"]["mixture"] = [
        [name, (float(weight) / 100).hex()]
        for name, weight in cut.preflight["weights"][stock.COMPARISON_ARM].items()
    ]
    cut.write("menu", cut.menu)
    with pytest.raises(SystemExit, match="2"):
        cut.run("check-menu", "rejected")
    assert "requires the approved reference schedule" in capsys.readouterr().err
    assert not (cut.tmp / "rejected.json").exists()


@pytest.mark.parametrize("challenger,neutral,error", [
    (None, FAVORABLE[2], 0),
    ("invalid_reply", FAVORABLE[2], 0),
    ("prompt_cap", FAVORABLE[2], 0),
    ("interrupted", FAVORABLE[2], 0),
    ([[1, 2, "B"]], FAVORABLE[2], 0),  # A substring of the first complete BPE is not BPE evidence.
    ([[0, 5, "C"]], FAVORABLE[2], 0),
    (FAVORABLE[1], [[0, 4, "B"]], 0),  # Stock is beaten, but the independent neutral is not.
    (FAVORABLE[1], FAVORABLE[2], 4),
])
def test_valid_insufficient_evidence_creates_no_active_order(cut, challenger, neutral, error):
    cut.receipt((FAVORABLE[0], challenger, neutral))
    cut.calibrate(errors=(error, error))
    preliminary = cut.run("decide", "preliminary")
    final = cut.final_replay(preliminary)
    decision = cut.run("elect", "kept-stock", output_manifest=challenger is None)
    assert decision["status"] == "stock"
    assert final["data_flops"] == decision["cost"]["fineweb_data_flops"]
    assert decision["finalization"]["fineweb_fingerprint"] == final["fingerprint"]
    assert decision["finalization"]["election_sha256"] == digest(encoded(preliminary))
    assert not (cut.tmp / "kept-stock.order.json").exists()
    if challenger == "interrupted":
        assert decision["cost"]["fineweb_data_flops"] == 2 * 123 * (24 + 17 + 5)


@pytest.mark.parametrize("wrong_declaration", [False, True])
def test_stock_election_cannot_omit_standard_manifest_accounting(cut, wrong_declaration, capsys):
    cut.receipt((FAVORABLE[0], None, FAVORABLE[2]))
    cut.calibrate()
    preliminary = cut.run("decide", "preliminary")
    if wrong_declaration:
        cut.final_replay(preliminary, wrong_flops=True)
    with pytest.raises(SystemExit, match="2"):
        cut.run("elect", "rejected")
    message = "book reconciled FineWeb FLOPs" if wrong_declaration else "final preflight for either outcome"
    assert message in capsys.readouterr().err
    assert not (cut.tmp / "rejected.json").exists()


@pytest.mark.parametrize("case, message", [
    ("wrong_support", "calibration does not cover the actual joint adverse support"),
    ("duplicate", "unknown, repeated, or out-of-time worker event"),
    ("unpriced_concurrency", "worker header does not bind exact queue, scored model, or budget"),
    ("repeated_byte", "invalid or overlapping BPE byte offsets"),
    ("malformed_score", "malformed normalized FineWeb intervals"),
    ("missing_terminal", "worker receipt is missing terminal results"),
    ("changed_crawl", "changed per-crawl paid target charge"),
    ("protected_context", "protected original exposure or context changed"),
    ("wrong_election", "combined native replay does not match the exact election"),
    ("wrong_flops", "final standard manifest does not preserve native contents or book reconciled FineWeb FLOPs"),
])
def test_untrustworthy_artifact_is_rejected_not_stock(cut, case, message, capsys):
    cut.receipt(FAVORABLE)
    if case == "wrong_support":
        cut.calibrate(wrong_support=True)
    elif case in ("repeated_byte", "changed_crawl", "protected_context"):
        rows = cut.menu["windows"][0]["rows"]
        if case == "repeated_byte":
            rows[1]["tokens"][1][1] = 0
        elif case == "changed_crawl":
            rows[1]["crawl"] = "other-crawl"
        else:
            rows[0]["protected"] = True
        cut.write("menu", cut.menu)
    elif case in ("duplicate", "malformed_score", "missing_terminal", "unpriced_concurrency"):
        if case == "malformed_score":
            cut.receipt((FAVORABLE[0], [[0, 3, "B"], [2, 5, "C"]], FAVORABLE[2]))
        else:
            cut.receipt(FAVORABLE[:2] if case == "missing_terminal" else FAVORABLE, duplicate=case == "duplicate",
                        concurrency=2 if case == "unpriced_concurrency" else 1)
    else:
        cut.calibrate()
        decision = cut.run("decide", "decision")
        cut.final_replay(decision, wrong_election=case == "wrong_election", wrong_flops=case == "wrong_flops")
    command = "elect" if case in ("wrong_support", "wrong_election", "wrong_flops") else "support"
    with pytest.raises(SystemExit, match="2"):
        cut.run(command, "rejected", output_manifest=command == "elect")
    assert message in capsys.readouterr().err
    assert not (cut.tmp / "rejected.json").exists()
    assert not (cut.tmp / "rejected.order.json").exists()
