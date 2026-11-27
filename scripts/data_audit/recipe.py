"""Verify the locked local inputs and optionally check the built recipe."""

import json
from pathlib import Path

from catalog_pt_code_election import FILENAME as CODEPARROT_ELECTION
from nanochat.datapipe import NGRAM, NGRAM_SHORT, PIPELINE_VERSION, sha256_file, suite_signature
from scripts import prepare_data

from .built import RECIPE_LOCK_FIELDS, _catalog_declaration, _files, _hash_string, _release_pins
from .sft import CATALOG, locate_shards


REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_PATH = "configs/data/focused.json"
_RELEASED_SUITE_FILES = {"data/val/code_val.jsonl", "data/val/math_val.jsonl"}
_REPOSITORY_FILES = {
    _CONFIG_PATH, "scripts/prepare_data.py", "scripts/decontaminate.py", "scripts/tok_train.py",
    "catalog_pt_full_capacity.py", "catalog_pt_code_election.py", "catalog_finemath_context_v2.py",
    "scripts/data_audit/built.py", "scripts/data_audit/recipe.py",
    "approved_catalog_contracts.py", "approved_mbpp_affirmative.py", "approved_mbpp_full_contracts.py",
    "approved_mbpp_remaining_normal.py", "approved_metamath_inverse.py", "approved_smol_worked.py",
    "v28_positive_contracts.py", "v28_magicoder_closed.py", "v28_magicoder_complement.py", "v28_metamath_closed.py",
    *("nanochat/" + n + ".py" for n in ("__init__", "common", "datapipe", "dataset", "execution", "tokenizer")),
    *("tasks/" + n + ".py" for n in (
        "common", "eval_suite", "gsm8k", "mbpp", "tinygsm", "magicoder", "metamath", "smoltalk",
        "registry", "customjson",
    )),
    *("scripts/data_audit/" + n + ".py" for n in (
        "__init__", "pretrain_quality", "pretrain_filters", "finemath_cumulative_rate",
        "gsm8k_filters", "sft", "sft_filters",
        "mbpp_boundary", "mbpp_coordinates", "mbpp_families", "mbpp_list_filter", "mbpp_semantics",
        "mbpp_contract_v13", "mbpp_contract_v14", "catalog_contracts",
        "tinygsm_bounds", "tinygsm_cohort_v22", "tinygsm_cohort_v23", "tinygsm_count_savings",
        "tinygsm_fraction_residual", "tinygsm_full", "tinygsm_relative_residual",
        "tinygsm_ordered_events", "tinygsm_quantity_proofs", "tinygsm_static_numeric",
        "tinygsm_delivery", "tinygsm_families", "tinygsm_filters", "tinygsm_geometry",
        "tinygsm_geometry_dedup_v26", "tinygsm_recipe_fraction_v25", "tinygsm_recipe_total_v26",
        "tinygsm_pitcher_proof", "tinygsm_proof_supplement", "tinygsm_recipe_batch_probe", "tinygsm_source_proofs",
        "tinygsm_stratified", "tinygsm_train_arithmetic",
        "tinygsm_trip_cost", "tinygsm_verified",
        "tinygsm_combined", "tinygsm_recipe_closure", "tinygsm_relation_closure", "tinygsm_roster_closure",
        "tinygsm_stock_closure", "tinygsm_two_event_fraction", "tinygsm_static_other",
        "tinygsm_other_age", "tinygsm_other_geometry", "tinygsm_other_money", "tinygsm_other_residual",
        "tinygsm_other_rounding", "tinygsm_other_sequences", "tinygsm_other_travel", "tinygsm_other_units",
        "tinygsm_joint_overlay", "tinygsm_other_joint_work",
        "tinygsm_retrace_overlay", "tinygsm_other_retrace",
    )),
    *_RELEASED_SUITE_FILES,
}
_REPOSITORY_SCOPE = (
    "reviewed checkout config, build/filter/formatter, tokenizer and exposure-loader source files, "
    "and the exact default released-suite file roster and opaque byte hashes; "
    "prospective inputs, not historical build or runtime attestation"
)


def _repository_inputs(config_path, declaration):
    if (not isinstance(declaration, dict) or set(declaration) != {"config", "files"}
            or declaration["config"] != _CONFIG_PATH):
        raise ValueError(f"repository_inputs must pin the checkout config {_CONFIG_PATH} and a files map")
    files = declaration["files"]
    if not isinstance(files, dict) or files.keys() != _REPOSITORY_FILES:
        raise ValueError("repository input pin roster differs from the reviewed checkout-relative files")
    if any(not _hash_string(digest) for digest in files.values()):
        raise ValueError("repository input pins must be lowercase SHA-256 digests")

    suite_dir = REPO_ROOT / "data" / "val"
    actual_suite = {p.relative_to(REPO_ROOT).as_posix() for p in suite_dir.glob("*.jsonl")}
    if actual_suite != _RELEASED_SUITE_FILES:
        raise ValueError(f"released suite file roster differs: observed {sorted(actual_suite)}")

    for name in sorted(files):
        path = REPO_ROOT / name
        if not path.resolve().is_relative_to(REPO_ROOT) or not path.is_file():
            raise ValueError(f"unsafe or missing repository input at {name}")
    if config_path.resolve() != (REPO_ROOT / _CONFIG_PATH).resolve():
        raise ValueError(f"--config must be the pinned checkout file {_CONFIG_PATH}")

    for name in sorted(files.keys() - _RELEASED_SUITE_FILES):
        if sha256_file(REPO_ROOT / name) != files[name]:
            raise ValueError(f"repository input SHA-256 mismatch at {name}")
    suites = suite_signature([str(suite_dir)])
    for entry in suites:
        name = f"data/val/{entry['file']}"
        if entry["sha256"] != files[name]:
            raise ValueError(f"repository input SHA-256 mismatch at {name}")
    return suites


def _specs(config):
    if not isinstance(config, dict) or set(config) - {"comment", "pretrain", "sft"}:
        raise ValueError("expected official pretraining/SFT build config (fixed RL is separate)")
    selected = {}
    for kind in ("pretrain", "sft"):
        group = config.get(kind, {})
        if not isinstance(group, dict):
            raise ValueError(f"invalid {kind} configuration")
        for alias, spec in group.items():
            if Path(alias).name != alias or alias in {"", ".", ".."} or not isinstance(spec, dict):
                raise ValueError(f"invalid {kind} source {alias!r}")
            prepare_data.check_catalog(kind, alias, spec)
            selected[kind, alias] = spec
    if not selected:
        raise ValueError("no configured sources")
    return selected


def _input_files(base, selected, inventory):
    if not isinstance(inventory, dict) or set(inventory) != {"pretrain", "sft"}:
        raise ValueError("raw_inputs must group pretrain and sft pins by registry")
    for kind in inventory:
        if not isinstance(inventory[kind], dict) or set(inventory[kind]) != {
            spec["registry"] for (stage, _), spec in selected.items() if stage == kind
        }:
            raise ValueError(f"{kind} raw registry pins must match the configured registries")
    files = {}
    inventoried = set()
    pretrain_counts = {}
    for (kind, alias), spec in selected.items():
        if kind == "pretrain":
            count = spec.get("num_shards")
            if type(count) is not int or count <= 0:
                raise ValueError(f"{alias}: locked pretraining requires a positive num_shards")
            registry = spec["registry"]
            pretrain_counts[registry] = max(count, pretrain_counts.get(registry, 0))
    # Raw pins belong to registries; each alias still has its own configured shard count.
    for (kind, alias), spec in selected.items():
        registry = spec["registry"]
        key = kind, registry
        pinned = inventory[kind][registry]
        if kind == "pretrain":
            if key in inventoried:
                continue
            if not isinstance(pinned, list) or len(pinned) != pretrain_counts[registry]:
                raise ValueError(f"{registry}: locked URL count must equal the largest configured num_shards")
            # All aliases use prefixes of this same ordered official listing.
            declaration = _catalog_declaration(kind, alias, {**spec, "num_shards": len(pinned)}, pinned)
            if declaration["status"] != "passed":
                raise ValueError(f"{alias} raw URL pins: {declaration['reason']}")
            entry = prepare_data.SOURCES[registry]
            directory = base / "raw" / entry["repo"].replace("/", "--") / entry["config"] / entry["split"]
            for i, pin in enumerate(pinned):
                if set(pin) != {"url", "sha256"} or not _hash_string(pin["sha256"]):
                    raise ValueError(f"{alias}: invalid raw parquet pin at position {i}")
                files[directory / f"{i:05d}.parquet"] = {"catalog_url": pin["url"], "sha256": pin["sha256"]}
        elif key not in inventoried:
            splits = CATALOG[registry][2]
            if not isinstance(pinned, dict) or set(pinned) != set(splits):
                raise ValueError(f"{registry}: locked splits must match the official SFT catalog")
            for split in splits:
                pins = pinned[split]
                if not isinstance(pins, list) or not pins or any(
                    not isinstance(pin, dict) or set(pin) != {"file", "sha256"} or not _hash_string(pin["sha256"])
                    for pin in pins
                ):
                    raise ValueError(f"{registry}/{split}: expected ordered raw parquet pins")
                paths = locate_shards(base, registry, split)
                if [p.name for p in paths] != [pin["file"] for pin in pins]:
                    raise ValueError(f"{registry}/{split}: cached shard listing missing or differs from the locked order")
                for path, pin in zip(paths, pins, strict=True):
                    files[path] = {"catalog_registry": registry, "catalog_split": split, "sha256": pin["sha256"]}
        inventoried.add(key)
    return files


def _pretrain_inputs(alias, spec, manifest, registry_pins):
    expected = [pin["url"] for pin in registry_pins[:spec["num_shards"]]]
    inputs = manifest.get("inputs")
    if (not isinstance(inputs, list) or any(not isinstance(item, dict) for item in inputs)
            or [item.get("url") for item in inputs] != expected):
        raise ValueError(f"{alias}: built pretrain input URL order differs from the locked declaration")


def _exposure(args, selected, lock, tokenizer_digest, token_bytes_digest, pins, sft_names, suites):
    from nanochat.dataset import load_mixture
    from tasks.registry import build_sft_mixture

    tokenizer = args.base_dir / "tokenizer" / "tokenizer.pkl"
    if sha256_file(tokenizer) != tokenizer_digest:
        raise ValueError(f"tokenizer SHA-256 mismatch at {tokenizer}")
    token_bytes = tokenizer.with_name("token_bytes.pt")
    if sha256_file(token_bytes) != token_bytes_digest:
        raise ValueError(f"token bytes SHA-256 mismatch at {token_bytes}")
    sidecar = {}
    if any(kind == "pretrain" and spec["registry"] == "codeparrot"
           for (kind, _), spec in selected.items()):
        expected = lock.get("codeparrot_election_sha256")
        if not _hash_string(expected):
            raise ValueError("release lock requires a CodeParrot election SHA-256 pin")
        path = args.base_dir / CODEPARROT_ELECTION
        if not path.is_file():
            raise ValueError(f"missing locked CodeParrot election at {path}")
        if sha256_file(path) != expected:
            raise ValueError(f"CodeParrot election SHA-256 mismatch at {path}")
        sidecar["codeparrot_election_sha256"] = expected
    for (kind, alias), spec in selected.items():
        root = args.base_dir / "data" / alias if kind == "pretrain" else args.base_dir / "data" / "sft" / alias
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError(f"{kind}/{alias}: expected an object in the built manifest")
        if (manifest.get("name"), manifest.get("kind"), manifest.get("spec"), manifest.get("fingerprint")) != (
            alias, kind, spec, pins[kind, alias]
        ):
            raise ValueError(f"{kind}/{alias}: built manifest differs from the locked recipe")
        decontamination = manifest.get("decontamination")
        if (manifest.get("pipeline_version") != PIPELINE_VERSION or not isinstance(decontamination, dict)
                or (decontamination.get("suites"), decontamination.get("ngram"),
                    decontamination.get("ngram_short")) != (suites, NGRAM, NGRAM_SHORT)
                or {"exclude", "excluded"} & decontamination.keys()):
            raise ValueError(f"{kind}/{alias}: built manifest differs from the default released-suite settings")
        files = {str(p.relative_to(root)): p.stat().st_size for split in _files(root, kind).values() for p in split}
        outputs = manifest["outputs"]
        declared = {output["file"]: output["bytes"] for output in outputs}
        if len(declared) != len(outputs):
            raise ValueError(f"{kind}/{alias}: duplicate output file entries in the manifest")
        if files != declared:
            raise ValueError(f"{kind}/{alias}: built output names or sizes differ from the manifest")
        if kind == "pretrain":
            _pretrain_inputs(alias, spec, manifest, lock["raw_inputs"][kind][spec["registry"]])
    pretrain = load_mixture(str(args.pretrain_mixture))
    if {alias for alias, _ in pretrain} != {name for kind, name in selected if kind == "pretrain"}:
        raise ValueError("official pretraining mixture does not match the configured pretraining aliases")
    sft = lock["sft_mixture"]
    train, val, _ = build_sft_mixture(sft["spec"])
    counts = {"train_occurrences": len(train), "validation_rows": len(val)}
    if any(sft[name] != value for name, value in counts.items()):
        raise ValueError(f"official SFT mixture counts differ from the lock: observed {counts}")
    return {"status": "passed", "tokenizer_sha256": tokenizer_digest, "token_bytes_sha256": token_bytes_digest,
            **sidecar,
            "declared_built_fingerprints": len(pins), "pretrain_weights": pretrain,
            "sft": {"spec": sft["spec"], "sources": sft_names, **counts},
            "scope": "built declarations with default released-suite settings and file sizes, not built content digests; "
                     "official SFT loader indexes JSONL rows"}


def audit(args):
    errors = []
    report = {"errors": errors, "status": "failed", "base_dir": str(args.base_dir),
              "repository_inputs": {"status": "not_observed", "scope": _REPOSITORY_SCOPE},
              "release_lock": str(args.release_lock), "raw_inputs": {"status": "not_observed"},
              "exposure": {"status": "not_observed",
                           "reason": "recipe pins or raw inputs did not pass" if args.verify_exposure else "not requested"}}
    try:
        lock = json.loads(args.release_lock.read_text(encoding="utf-8"))
        if not isinstance(lock, dict) or not (RECIPE_LOCK_FIELDS | {"repository_inputs", "token_bytes_sha256"}) <= lock.keys():
            raise ValueError("release lock requires complete recipe and repository input pins, including token_bytes_sha256")
        suites = _repository_inputs(args.config, lock["repository_inputs"])
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        errors.append(f"repository inputs: {exc}")
        report["repository_inputs"]["status"] = "failed"
        return report
    report["repository_inputs"].update(
        status="passed", config=_CONFIG_PATH, files=len(_REPOSITORY_FILES), released_suite=suites,
    )
    try:
        from tasks.registry import mixture_sources

        selected = _specs(json.loads(args.config.read_text(encoding="utf-8")))
        tokenizer, token_bytes, pins = _release_pins(lock, selected)
        if {(kind, name) for kind, group in lock["sources"].items() for name in group} != selected.keys():
            raise ValueError("locked output alias roster differs from the build config")
        pretrain_digest = lock["pretrain_mixture_sha256"]
        if not _hash_string(pretrain_digest) or sha256_file(args.pretrain_mixture) != pretrain_digest:
            raise ValueError(f"pretraining mixture SHA-256 mismatch at {args.pretrain_mixture}")
        sft = lock["sft_mixture"]
        counts = ("train_occurrences", "validation_rows")
        if (not isinstance(sft, dict) or set(sft) != {"spec", *counts} or not isinstance(sft["spec"], str)
                or any(type(sft[key]) != int or sft[key] < 1 for key in counts)):
            raise ValueError("expected a locked SFT mixture spec and positive train/validation counts")
        sft_names = mixture_sources(sft["spec"])
        if len(sft_names) != len(set(sft_names)) or any(("sft", alias) not in selected for alias in sft_names):
            raise ValueError("locked SFT mixture must use distinct configured SFT aliases")
        files = _input_files(args.base_dir, selected, lock["raw_inputs"])
    except (AssertionError, KeyError, OSError, TypeError, ValueError) as exc:
        errors.append(f"recipe: {exc}")
        return report

    observations = {}
    for path, pin in files.items():
        key = str(path.relative_to(args.base_dir))
        observed = {**pin, "status": "failed"}
        observations[key] = observed
        try:
            observed["observed_sha256"] = sha256_file(path)
            if observed["observed_sha256"] != pin["sha256"]:
                raise ValueError("raw input SHA-256 mismatch")
            observed["status"] = "passed"
        except (OSError, ValueError) as exc:
            errors.append(f"{key}: {exc}")
    report["raw_inputs"] = {"status": "failed" if errors else "passed", "files": observations,
                            "scope": "local cache bytes and SFT listing order; remote URL revisions not queried"}
    if args.verify_exposure and not errors:
        try:
            report["exposure"] = _exposure(args, selected, lock, tokenizer, token_bytes, pins, sft_names, suites)
        except (AssertionError, KeyError, OSError, OverflowError, TypeError, ValueError) as exc:
            errors.append(f"exposure: {exc}")
            report["exposure"] = {"status": "failed", "reason": str(exc)}
    report["status"] = "failed" if errors else "passed"
    return report
