"""Opt-in frozen pool on one pinned parent, using stock RL sampling and rewards.

Nothing here updates a model or measures a training trajectory. Stock TinyGSM
reference admission and code rewards can execute programs; an authorized
operator must provide isolation outside this tool.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
import os
import sys

from . import rl_accounting as accounting
from .decision import COURSE_REVISION, check_course_files
from .runtime import sha256_file, source_revision


MAX_GROUPS = 4
MAX_CANDIDATES = 32
MAX_PROMPT = 8192  # existing rl-probe observation format


def _launch(doc, run_id):
    require = accounting._require
    require(doc.get("schema_version") == 1 and doc.get("run_id") == run_id, "frozen RL pool launch run ID mismatch")
    accounting._id(doc["parent_checkpoint_id"])
    for field in ("parent_checkpoint_sha256", "parent_metadata_sha256", "tokenizer_sha256"):
        require(accounting._digest(doc[field]), f"invalid frozen RL pool pin: {field}")
    sizes = doc["groups_per_domain"]
    require(sizes.keys() == set(accounting.DOMAINS) and any(sizes.values())
            and all(accounting._int(n) and n <= MAX_GROUPS for n in sizes.values()),
            f"frozen RL pool requires 0–{MAX_GROUPS} groups per domain, with at least one active domain")
    sources = doc["data_fingerprints"]
    require(set(sources) == {source for d in accounting.DOMAINS if sizes[d] for source in accounting.SOURCES[d]}
            and all(accounting._digest(pin) for pin in sources.values()), "frozen pool requires exact active stock source fingerprints")
    require(doc["device_type"] in {"cpu", "cuda", "mps"}, "frozen RL pool requires an explicit device type")
    if "expected_roster" in doc:
        expected = doc["expected_roster"]
        require(isinstance(expected, dict) and expected.keys() == sizes.keys()
                and all(isinstance(expected[d], list) and len(expected[d]) == sizes[d]
                and all(isinstance(i, str) and i for i in expected[d]) for d in sizes), "invalid frozen RL pool expected roster")
    return doc


def _provenance(launch):
    revision = launch["source_revision"]
    require = accounting._require
    require(revision and source_revision() == revision, "frozen RL pool project revision is not checkout HEAD")
    course = check_course_files(accounting.COURSE_FILES)
    project = accounting._committed_sources(accounting.ROOT, revision)
    require(all(project[path] == pin for path, pin in course.items()), "frozen RL pool project changes protected course files")
    editable = (*accounting.PROJECT_FILES, accounting.EDITABLE_MODEL)
    for name in editable:
        require(sha256_file(accounting.ROOT / name) == project[name], f"uncommitted frozen-pool project source: {name}")
    return {"source_revision": revision, "course_revision": COURSE_REVISION, "course_sources": course,
            "project_sources": {name: project[name] for name in accounting.PROJECT_FILES},
            "editable_model_sha256": project[accounting.EDITABLE_MODEL], "producer_sha256": sha256_file(__file__)}


def _take(stream, size):
    """Keep the unmodified stream and fail rather than silently substitute draws."""
    accounting._require(sys.gettrace() is None, "frozen RL pool cannot replace an existing trace hook")
    index_code = stream._next_index.__code__
    attempts = 0

    def dispatch(frame, event, arg):
        nonlocal attempts
        if event == "call" and frame.f_code is index_code and frame.f_locals.get("self") is stream:
            attempts += 1
            if attempts > MAX_CANDIDATES:
                raise ValueError(f"stock RL stream found too few eligible problems in {MAX_CANDIDATES} candidate attempts")
        return None

    try:
        sys.settrace(dispatch)
        problems = stream.take(size)
    finally:
        sys.settrace(None)
    return problems, attempts


def _draw(launch, rl, build_task, fingerprints, read_manifest, exclude_signature):
    domains = [d for d in accounting.DOMAINS if launch["groups_per_domain"][d]]
    names = [name for d in domains for name in rl.SOURCES[d]]
    observed = fingerprints(names, "rl")
    accounting._require(observed == launch["data_fingerprints"], "stock RL source fingerprints differ from the frozen pool launch")
    for name in names:
        manifest = read_manifest(name, "rl")
        accounting._require(manifest["spec"] == rl.PROBLEM_SOURCES[name]
                            and manifest["decontamination"].get("exclude") == exclude_signature(rl.excluded_problems(name)),
                            f"frozen pool requires the unchanged RL source spec and exclude list: {name}")
    tasks = {name: build_task(name, kind="rl")[0] for name in names}
    selected, attempts = {}, {}
    roster = {d: [] for d in accounting.DOMAINS}
    for i, domain in enumerate(domains):
        stream = rl.ProblemStream(domain, tasks, seed=1234 + i)
        selected[domain], attempts[domain] = _take(stream, launch["groups_per_domain"][domain])
        roster[domain] = [p["id"] for p in selected[domain]]
    if "expected_roster" in launch:
        accounting._require(roster == launch["expected_roster"], "stock RL first eligible draws differ from the frozen expected roster")
    return selected, roster, attempts


def _sample(selected, model, tokenizer, engine, rl, charge, no_grad):
    special = {name: tokenizer.encode_special(f"<|{name}|>")
               for name in ("assistant_end", "python_end", "output_start", "output_end")}
    steps = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, (domain, problems) in enumerate(selected.items()):
            prompts = [tokenizer.render_for_completion(p["conversation"]) for p in problems]
            accounting._require(all(0 < len(p) <= MAX_PROMPT for p in prompts), "frozen RL prompt exceeds the observation token limit")
            seeds = [rl.rollout_seed(p, i) for p in problems]
            with no_grad():
                completions, columns = engine.generate_multi(prompts, num_samples=rl.NUM_SAMPLES, max_tokens=rl.MAX_NEW_TOKENS,
                                                              temperature=rl.TEMPERATURE, top_k=rl.TOP_K, seeds=seeds)
            accounting._require(len(completions) == len(columns) == len(problems)
                                and all(len(samples) == rl.NUM_SAMPLES for samples in completions),
                                "stock frozen RL rollout returned incomplete groups")
            jobs = [(p, tokenizer.decode(c)) for p, samples in zip(problems, completions, strict=True) for c in samples]
            rewards = list(pool.map(lambda job: rl.reward(*job), jobs))
            groups = [{"id": p["id"], "source": p["source"], "rank": 0, "prompt": prompt,
                       "completions": generated, "rewards": rewards[g * rl.NUM_SAMPLES:(g + 1) * rl.NUM_SAMPLES],
                       "decode_steps": col, "rollout_seed": seed,
                       "generation_flops": charge(model, len(prompt), rl.NUM_SAMPLES, col)}
                      for g, (p, prompt, generated, col, seed) in enumerate(
                          zip(problems, prompts, completions, columns, seeds, strict=True))]
            steps.append({"step": i + 1, "domain": domain, "groups": groups})
    return {"schema_version": 1, "mode": "frozen_replay", "world_size": 1, "special": special, "steps": steps}


def _execute(args, launch, provenance):
    from .probes import _domain_summary, _rl_observations

    base = accounting._base_dir()
    model_path, meta_path = accounting._paths(base, launch["parent_checkpoint_id"])
    accounting._object(meta_path, expected_sha256=launch["parent_metadata_sha256"])
    accounting._require(sha256_file(model_path) == launch["parent_checkpoint_sha256"], "frozen RL parent checkpoint pin mismatch")
    accounting._check_tokenizer(base, launch)
    accounting._check_data(base, launch)
    with redirect_stdout(sys.stderr):
        import torch
        from nanochat import rl
        from nanochat.checkpoint_manager import load_model
        from nanochat.common import COMPUTE_DTYPE
        from nanochat.compute import generation_flops
        from nanochat.datapipe import exclude_signature, fingerprints, read_manifest
        from nanochat.engine import Engine
        from tasks.registry import build_task

        stage, tag, step = accounting._id(launch["parent_checkpoint_id"])
        device = torch.device(launch["device_type"])
        model, tokenizer, _ = load_model(stage, device, phase="eval", model_tag=tag, step=step)
        model.eval()
        selected, roster, attempts = _draw(launch, rl, build_task, fingerprints, read_manifest, exclude_signature)
        rows = _sample(selected, model, tokenizer, Engine(model, tokenizer), rl, generation_flops, torch.no_grad)
        mode, replay = _rl_observations(rows, rl=rl)
    accounting._require(_provenance(launch) == provenance, "frozen RL pool sources changed during observation")
    return rows | provenance | {"tool": args.command, "scope": "frozen_replay", "status": "ok", "run_id": args.run_id,
            "launch_sha256": accounting._sha(accounting._encode(launch)), "isolation": accounting.ISOLATION,
            "checkpoint_id": launch["parent_checkpoint_id"], "checkpoint_sha256": launch["parent_checkpoint_sha256"],
            "metadata_sha256": launch["parent_metadata_sha256"], "tokenizer_sha256": launch["tokenizer_sha256"],
            "data_fingerprints": launch["data_fingerprints"], "roster": roster, "eligibility_attempts": attempts,
            "sampler": {"num_samples": rl.NUM_SAMPLES, "max_new_tokens": rl.MAX_NEW_TOKENS,
                        "temperature": rl.TEMPERATURE, "top_k": rl.TOP_K},
            "layout": {"device_type": device.type, "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
                       "dtype": str(COMPUTE_DTYPE), "torch_version": str(torch.__version__), "world_size": 1},
            "credit_summary": _domain_summary(replay, [], mode), "replay_diagnostics": replay,
            "qualification": {"training_trajectory": "not_observed", "positive_learning_rate": "not_observed",
                              "optimizer_update": "not_observed"},
            "limits": ["Bounded first eligible stock problem groups, sampled together on the unchanged parent with no updates.",
                       "Eligibility can vary by host if fixed TinyGSM references time out. Reuse expected_roster to require the same IDs.",
                       "Subset generation batches can differ numerically from complete stock rank batches."]}


def _command(args):
    accounting._require(args.execute, "explicit --execute is required for frozen RL pool observations")
    accounting._require(args.isolated_offline, "--isolated-offline is required: stock code rewards are not a security sandbox")
    accounting._require(not {"RANK", "LOCAL_RANK", "WORLD_SIZE"} & os.environ.keys(), "frozen RL pool is a single-process observation")
    if args.output is not None:
        accounting._require(not args.output.exists() and args.output.parent.is_dir(), "frozen RL pool output must be a new file in an existing directory")
    launch = _launch(accounting._object(args.launch), args.run_id)
    return _execute(args, launch, _provenance(launch))


def register(subparsers):
    parser = subparsers.add_parser("rl-freeze-pool", help="observe bounded stock RL rewards and masks on a frozen parent")
    parser.add_argument("--launch", type=Path, required=True, help="explicit parent, tokenizer, source and frozen pool launch pins")
    parser.add_argument("--execute", action="store_true", help="authorize real stock sampling and reward execution")
    parser.add_argument("--isolated-offline", action="store_true",
                        help="attest external network-off, host/secrets isolation, and read-only pinned inputs")
    parser.set_defaults(handler=_command)
