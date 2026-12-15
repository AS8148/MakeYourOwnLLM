import json
from argparse import Namespace

import pytest

from scripts.data_audit import qwen_fineweb_calibration as audit
from scripts.data_audit import qwen_fineweb_selection as election
from scripts.data_audit.qwen_fineweb_selection import _digest, _json


def identity(name):
    return _digest(name.encode())


def claims(side, name, *indices):
    return [(side, identity(name), i, {"gained": "b", "lost": "c"}[side]) for i in indices]


class Audit:
    def __init__(self, tmp_path, support, *, samples=10, alpha=(1, 20)):
        self.root = tmp_path
        self.files = {}
        self.pins = {}
        self.seed = tmp_path / "seed"
        self.seed.write_bytes(bytes(range(32)))
        self.protocol = {"schema": audit.PROTOCOL_SCHEMA, "family_alpha": alpha,
                         "samples_per_stratum": samples, "seed_sha256": _digest(self.seed.read_bytes())}
        self.put("protocol", self.protocol)
        self.menu = {"schema": election.MENU_SCHEMA, "queue_sha256": identity("queue"),
                     "calibration_protocol_sha256": self.pins["protocol"], "lineage_review_sha256": identity("lineage"),
                     "windows": [{"id": window} for window in support], "budget": {"auxiliary_wall_ms": 10}}
        self.put("menu", self.menu)
        self.support = support
        self.worker_cost = {"metered": [8, 5], "unmetered_reserved": [0, 0], "outcomes": {"scored": 1}}
        self.receipt = {"schema": audit.SUPPORT_SCHEMA, "menu_sha256": self.pins["menu"],
                        "queue_sha256": self.menu["queue_sha256"], "worker_sha256": identity("worker"),
                        "support": support, "joint_support_sha256": _digest(_json(support)), "worker_cost": self.worker_cost}
        self.put("support", self.receipt)
        self.cost = {"active_params": 123, "active_params_evidence_sha256": identity("params"),
                     "deployment_sha256": identity("deployment"), "inventory_sha256": identity("call inventory"),
                     "auxiliary": [{"receipt_sha256": identity("auxiliary receipt"),
                                    "prompt_tokens_upper": 3, "completion_tokens_upper": 1}]}
        self.put("cost", self.cost)

    def put(self, name, value):
        file = self.root / (name + ".json")
        raw = value if isinstance(value, bytes) else _json(value)
        file.write_bytes(raw)
        self.files[name] = file
        self.pins[name] = _digest(raw)

    def run(self, phase, filename):
        names = ["menu", "protocol"]
        path = self.root / filename
        args = [phase, "--out-result", str(path)]
        if phase != "plan":
            names.append("support")
            args += ["--seed", str(self.seed)]
        if phase == "compile":
            names += ["blind", "audit-evidence", "cost"]
        for name in names:
            args += [f"--{name}", str(self.files[name]), f"--{name}-sha256", self.pins[name]]
        audit.main(args)
        return json.loads(path.read_bytes())

    def draw(self):
        blind = self.run("draw", "initial-draw.json")
        self.put("blind", blind)
        return blind

    def label(self, rows):
        self.evidence = {"schema": audit.EVIDENCE_SCHEMA, "protocol_sha256": self.pins["protocol"],
                         "support_sha256": self.pins["support"], "blind_sample_sha256": self.pins["blind"],
                         "lineage_review_sha256": self.menu["lineage_review_sha256"], "labels": rows}
        self.put("audit-evidence", self.evidence)


def reject(run, phase, capsys, message):
    with pytest.raises(SystemExit) as exc:
        run.run(phase, "rejected.json")
    assert exc.value.code == 2
    assert message in capsys.readouterr().err
    assert not (run.root / "rejected.json").exists()


def test_shared_observation_and_adverse_labels_reach_selector(tmp_path):
    shared = claims("gained", "shared", 1, 2)
    support = {"w": {"stock": shared + claims("lost", "stock", 1),
                      "neutral": shared + claims("lost", "neutral", 1, 2)}}
    run = Audit(tmp_path, support)
    plan = run.run("plan", "frozen.json")
    assert set(plan) == {"schema", "menu_sha256", "queue_sha256", "protocol_sha256", "seed_sha256",
                         "family_alpha", "samples_per_stratum"}
    blind = run.draw()
    observed = {(row["original_sha256"], row["bpe_idx"]): row["sample_id"] for row in blind}
    assert len(blind) == len(observed) == 5
    assert all(set(row) == {"sample_id", "original_sha256", "bpe_idx"} for row in blind)
    assert list(observed.values()) == sorted(observed.values())
    run.label([(observed[identity("shared"), 1], "C"), (observed[identity("shared"), 2], "B"),
               (observed[identity("stock"), 1], "U"), (observed[identity("neutral"), 2], "C")])
    result = run.run("compile", "calibration.json")
    assert result["audit_evidence_sha256"] == run.pins["audit-evidence"]
    assert result["cost"] == run.cost
    path = tmp_path / "calibration.json"
    bounds, cost = election._calibrate(
        Namespace(calibration=path, calibration_sha256=_digest(path.read_bytes()), menu_sha256=run.pins["menu"],
                  queue_sha256=run.menu["queue_sha256"], worker_sha256=run.receipt["worker_sha256"]),
        run.menu, support, run.worker_cost,
    )
    # Each comparison must absorb the single misclassified shared position;
    # stock additionally has an ambiguous label, neutral an unobserved one.
    assert bounds == {"w": {"stock": 2, "neutral": 2}}
    assert cost["fineweb_data_flops"] == 2 * 123 * (8 + 5 + 3 + 1)


def test_sparse_cells_share_one_window_spanning_family_and_replay(tmp_path):
    gained = claims("gained", "shared", *range(1, 5))
    removed = claims("lost", "second-window", *range(1, 5))
    support = {"w": {"stock": gained + claims("lost", "stock", *range(1, 5)),
                      "neutral": gained + claims("lost", "neutral", *range(1, 5))},
               "x": {"stock": removed, "neutral": removed}}
    run = Audit(tmp_path, support, samples=2, alpha=(1, 2))
    blind = run.draw()
    assert blind == run.run("draw", "replayed.json")
    for name in ("shared", "stock", "neutral", "second-window"):
        assert len({row["bpe_idx"] for row in blind if row["original_sha256"] == identity(name)}) == 2
    run.label([(row["sample_id"], "B" if row["original_sha256"] == identity("shared") else "C") for row in blind])
    result = run.run("compile", "calibration.json")
    # At alpha=1/8 in each of four cells, M=2 has P(0)=1/6 and M=3 has P(0)=0.
    assert result["upper_error_bpe"] == {"w": {"stock": 4, "neutral": 4}, "x": {"stock": 2, "neutral": 2}}


@pytest.mark.parametrize("change", [{"family_alpha": [9, 10]}, {"samples_per_stratum": 1},
                                    {"seed_sha256": identity("other seed")}])
def test_protocol_cannot_be_changed_after_draw(tmp_path, capsys, change):
    support = {"w": {"stock": claims("gained", "shared", 1, 2, 3), "neutral": []}}
    run = Audit(tmp_path, support, samples=2)
    run.draw()
    run.label([])
    run.put("protocol", run.protocol | change)
    reject(run, "compile", capsys, "menu does not bind the frozen audit protocol")


def test_seed_and_exact_support_receipt_are_independently_bound(tmp_path, capsys):
    support = {"w": {"stock": claims("gained", "shared", 1, 2, 3), "neutral": []}}
    run = Audit(tmp_path, support, samples=2)
    blind = run.draw()
    run.label([])
    seed = run.seed.read_bytes()
    run.seed.write_bytes(bytes(reversed(seed)))
    reject(run, "compile", capsys, "revealed seed SHA-256 mismatch")
    run.seed.write_bytes(seed)
    run.files["support"].write_bytes(json.dumps(run.receipt, indent=2).encode())
    reject(run, "compile", capsys, "support SHA-256 mismatch")
    run.put("support", run.files["support"].read_bytes())
    repeated = run.run("draw", "same-support.json")
    assert {row["bpe_idx"] for row in repeated} == {row["bpe_idx"] for row in blind}
    assert {row["sample_id"] for row in repeated}.isdisjoint(row["sample_id"] for row in blind)
    reject(run, "compile", capsys, "blind draw does not match the replayed sample")


@pytest.mark.parametrize("problem", ["duplicate", "unselected", "wrong draw", "wrong lineage", "changed bytes"])
def test_label_evidence_rejects_duplicate_or_misbinding(tmp_path, capsys, problem):
    support = {"w": {"stock": claims("gained", "shared", 1), "neutral": []}}
    run = Audit(tmp_path, support)
    ident = run.draw()[0]["sample_id"]
    run.label([(ident, "B")])
    expected = "unknown, duplicate, or invalid audit label"
    if problem == "duplicate":
        run.evidence["labels"].append((ident, "B"))
    elif problem == "unselected":
        run.evidence["labels"].append((identity("not drawn"), "B"))
    elif problem == "wrong draw":
        run.evidence["blind_sample_sha256"] = identity("wrong draw")
        expected = "audit evidence does not match"
    elif problem == "wrong lineage":
        run.evidence["lineage_review_sha256"] = identity("wrong lineage")
        expected = "audit evidence does not match"
    if problem == "changed bytes":
        run.files["audit-evidence"].write_bytes(_json(run.evidence | {"labels": []}))
        expected = "audit evidence SHA-256 mismatch"
    else:
        run.put("audit-evidence", run.evidence)
    reject(run, "compile", capsys, expected)


@pytest.mark.parametrize("problem", ["duplicate", "direction", "joint digest"])
def test_malformed_support_cannot_be_frozen_into_a_draw(tmp_path, capsys, problem):
    gained = claims("gained", "shared", 1)
    stock, neutral = gained, gained
    if problem == "duplicate":
        stock = gained + gained
        expected = "duplicate adverse claim"
    elif problem == "direction":
        neutral = claims("lost", "shared", 1)
        expected = "inconsistent or duplicate adverse token identity"
    else:
        expected = "joint support SHA-256 mismatch"
    run = Audit(tmp_path, {"w": {"stock": stock, "neutral": neutral}})
    if problem == "joint digest":
        run.put("support", run.receipt | {"joint_support_sha256": identity("unrelated claims")})
    reject(run, "draw", capsys, expected)


def test_zero_residual_support_needs_no_adjudication(tmp_path):
    run = Audit(tmp_path, {"w": {"stock": [], "neutral": []}})
    assert run.draw() == []
    run.label([])
    assert run.run("compile", "calibration.json")["upper_error_bpe"] == {"w": {"stock": 0, "neutral": 0}}


@pytest.mark.parametrize("problem", ["pin", "double charge", "nonfinite"])
def test_cost_is_independently_pinned_and_safe_to_reconcile(tmp_path, capsys, problem):
    run = Audit(tmp_path, {"w": {"stock": [], "neutral": []}})
    run.draw()
    run.label([])
    if problem == "pin":
        run.files["cost"].write_bytes(_json(run.cost | {"active_params": 12}))
        expected = "cost SHA-256 mismatch"
    elif problem == "double charge":
        run.cost["auxiliary"][0]["receipt_sha256"] = run.receipt["worker_sha256"]
        run.put("cost", run.cost)
        expected = "unmetered or repeated auxiliary scoring charge"
    else:
        run.put("cost", run.cost | {"active_params": 10**400})
        expected = "nonfinite FineWeb scoring charge"
    reject(run, "compile", capsys, expected)
