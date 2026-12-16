"""Read and write the allowlists of documents kept by a Qwen selection pass.

An allowlist is a list of `datapipe.doc_key` values (40 lowercase hex characters). The data
filters load it with `load_pinned_allowlist` and keep a document only if its key is listed:
`reviewed_pretrain.py` for FineMath and `_sft_clean_io.py` for the SFT sources. The expected
SHA-256 of the file is passed in by the caller, so a changed list cannot silently change the
selected data. Formats: `.json` or `.json.gz` (a list, or an object with a `doc_keys` list) and,
for the SFT lists, `.txt.gz` with one key per line.
"""

from __future__ import annotations

import gzip
import json
import re
from hashlib import sha256
from pathlib import Path
from typing import Any

# A doc_key is the SHA-1 hex digest of a document (`nanochat.datapipe.doc_key`).
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")


def _validate_doc_keys(
    keys: object,
    path_str: str,
    *,
    require_nonempty: bool,
    error_message: str,
) -> frozenset[str]:
    """Return the keys as a frozenset, or raise ValueError if one is not a 40-hex doc_key."""
    if (
        not isinstance(keys, list)
        or (require_nonempty and not keys)
        or not all(isinstance(k, str) and _HEX40_RE.fullmatch(k) for k in keys)
    ):
        raise ValueError(error_message.format(path=path_str))
    return frozenset(keys)


def load_pinned_allowlist(
    path_str: str,
    expected_sha256: str,
    *,
    require_nonempty: bool = False,
    allow_txt_gz: bool = True,
    label: str = "Allowlist",
) -> frozenset[str]:
    """Load a SHA-256-pinned 40-hex doc_key allowlist from `.json`, `.json.gz`, or `.txt.gz`."""
    raw = Path(path_str).read_bytes()
    actual = sha256(raw).hexdigest()
    # An empty expected digest skips the check; the data filters refuse to run without one.
    if expected_sha256 and actual != expected_sha256:
        raise ValueError(
            f"{label} SHA-256 mismatch for {path_str}: expected {expected_sha256}, got {actual}"
        )
    lower = path_str.lower()
    if lower.endswith(".json.gz"):
        payload = json.loads(gzip.decompress(raw).decode("utf-8"))
        keys = payload.get("doc_keys") if isinstance(payload, dict) else payload
        return _validate_doc_keys(
            keys,
            path_str,
            require_nonempty=require_nonempty,
            error_message="Invalid doc_key allowlist in {path}",
        )
    if allow_txt_gz and lower.endswith(".txt.gz"):
        lines = gzip.decompress(raw).decode("utf-8").splitlines()
        keys = [line.strip() for line in lines if line.strip()]
        return _validate_doc_keys(
            keys,
            path_str,
            require_nonempty=require_nonempty,
            error_message="Invalid line-delimited 40-hex doc_key allowlist in {path}",
        )
    payload = json.loads(raw.decode("utf-8"))
    keys = payload.get("doc_keys") if isinstance(payload, dict) else payload
    return _validate_doc_keys(
        keys,
        path_str,
        require_nonempty=require_nonempty,
        error_message="Invalid doc_key allowlist in {path}",
    )


def write_allowlist_json(out_path: str | Path, payload: dict[str, Any]) -> str:
    """Write a canonical sorted-key allowlist JSON file and return its hex SHA-256 digest."""
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    Path(out_path).write_bytes(raw)
    return sha256(raw).hexdigest()
