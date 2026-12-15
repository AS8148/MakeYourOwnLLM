"""MetaMathQA and GSM8K deterministic clean SFT filters."""

from __future__ import annotations

import ast
import math
import os
import re
from collections import defaultdict
from fractions import Fraction
from functools import cache
from hashlib import sha256
from pathlib import Path
from typing import Any

from nanochat.common import get_base_dir
from nanochat.datapipe import doc_key
from scripts.data_audit._sft_clean_io import (
    MAX_METAMATH_PER_PARENT,
    MAX_SFT_BPE_TOKENS,
    _check_env_allowlist,
    _facade,
    rendered_sft_token_length,
)
from scripts.data_audit.gsm8k_filters import _BINARY_OP, _FINAL_LABEL
from scripts.data_audit.reviewed_pretrain import (
    _APPROXIMATE as _FM_APPROXIMATE,
)
from scripts.data_audit.reviewed_pretrain import (
    _EQUATION as _FM_EQUATION,
)
from scripts.data_audit.reviewed_pretrain import (
    _FRACTION as _FM_FRACTION,
)
from scripts.data_audit.reviewed_pretrain import (
    _LEFT_OPERATOR as _FM_LEFT_OPERATOR,
)
from scripts.data_audit.reviewed_pretrain import (
    _MATH_TRANSLATE as _FM_MATH_TRANSLATE,
)
from scripts.data_audit.reviewed_pretrain import (
    _RIGHT_BOUNDARY as _FM_RIGHT_BOUNDARY,
)
from scripts.data_audit.reviewed_pretrain import (
    _equation_agrees,
)
from scripts.data_audit.reviewed_sft import gsm8k_reason, keep_gsm8k
from scripts.data_audit.sft import arithmetic as _sft_arithmetic
from scripts.data_audit.sft import number as _sft_number
from scripts.data_v1_filters import sft_partition
from tasks.eval_suite import extract_math_answer, math_answers_match

ARITHMETIC_EQUATION_RE = re.compile(
    r"(?<!\d)(?:"
    r"\$?(?:\d{2,3}|\d{1,3},\d{3})\s*[+-]\s*\$?(?:\d{2,3}|\d{1,3},\d{3})"
    r"|\$?\d{2}\s*[*×x]\s*\$?\d{2}"
    r"|\$?\d\s*[+\-*×/÷]\s*\$?\d\s*[+\-*×/÷]\s*\$?\d"
    r")\s*=\s*-?\$?\d[\d,]*(?!\d)"
)
BROAD_ARITH_RE = re.compile(
    r"(?<!\d)\$?\d[\d,]*(?:\.\d+)?\s*[+\-*×x/÷]\s*\$?\d[\d,]*(?:\.\d+)?\s*=\s*-?\$?\d[\d,]*(?:\.\d+)?"
)

_THOUSANDS_COMMA_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")
_SIMPLE_DECIMAL_RE = re.compile(r"^[+-]?\d*\.(\d+)$")
_ASCII_MUL_RE = re.compile(r"(?<=[\d)])\s*[xX]\s*(?=[(.\d])")
_DOLLAR_NUM_RE = re.compile(r"\$(?=\d)")
_LEFT_RATIO_SKIP_RE = re.compile(
    r"(?i)(?:%\s*of|(?:\d+\s*/\s*\d+(?:th|st|nd|rd)?|half|third|quarter|fourth|fifth|percent)\s+of"
    r"|\b[a-zA-Z]\s*[*+\-/^]?|\))\s*$"
)
_VAR_ADJ_LEFT_RE = re.compile(r"[a-zA-Z)\]]\s*$")
_STACKED_DIV_RE = re.compile(r"\d+\s*/\s*\d+\s*/\s*\d+")

_METAMATH_INTERROGATIVE_RE = re.compile(
    r"(?i)(?:\?|\b(?:how\s+(?:many|much|long|far|old|fast|tall|high|big|wide|often|heavy)|"
    r"what(?:'s|\s+(?:is|was|were|are|will|would|percent|percentage|fraction|part|total|number|amount|price|cost|value|distance|age|speed|rate|ratio|time|area|perimeter|volume|length|width|height|weight|sum|difference|product|average|mean|remainder))|"
    r"find|calculate|compute|determine|determining|solve|wants?\s+to\s+know|would\s+like\s+to\s+know|needs?\s+to\s+know|asks?\s+(?:for|how|what|to))\b)"
)
_METAMATH_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

_GSM8K_NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+"
_GSM8K_UNCALLED_BINOP_EQ_RE = re.compile(
    rf"(?<!\d)\$?(?:{_GSM8K_NUM})%?"
    r"[ \t]*[+\-*/×÷xX\u2212\u2013][ \t]*"
    rf"\$?(?:{_GSM8K_NUM})%?"
    rf"[ \t]*=[ \t]*[+\-\u2212]?\$?(?:{_GSM8K_NUM})%?"
)


def _is_standard_decimal_rounding(candidate: str) -> bool:
    """True if a 2-sided equation `lhs = rhs_decimal` matches standard rounding (>=1 decimal or float64)."""
    parts = [p.strip() for p in candidate.split("=")]
    if len(parts) != 2:
        return False
    m_dec = _SIMPLE_DECIMAL_RE.match(parts[1])
    if not m_dec or len(m_dec.group(1)) < 1:
        return False
    decimals = len(m_dec.group(1))
    try:
        rhs_val = Fraction(parts[1])
        node = ast.parse(parts[0].replace("^", "**"), mode="eval").body

        def _eval(n: ast.AST) -> Fraction:
            if isinstance(n, ast.Constant) and type(n.value) in (int, float):
                return Fraction(str(n.value))
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
                v = _eval(n.operand)
                return v if isinstance(n.op, ast.UAdd) else -v
            if isinstance(n, ast.BinOp):
                lhs, rhs = _eval(n.left), _eval(n.right)
                if isinstance(n.op, ast.Add):
                    return lhs + rhs
                if isinstance(n.op, ast.Sub):
                    return lhs - rhs
                if isinstance(n.op, ast.Mult):
                    return lhs * rhs
                if isinstance(n.op, ast.Div):
                    return lhs / rhs
                if isinstance(n.op, ast.Pow) and rhs.denominator == 1 and 0 <= rhs <= 8:
                    return lhs ** int(rhs)
            raise ValueError

        lhs_val = _eval(node)
    except (SyntaxError, ValueError, TypeError, ZeroDivisionError, OverflowError, RecursionError, MemoryError):
        return False
    if decimals == 1 and (lhs_val * 10).denominator == 1:
        return False
    tol = Fraction(5, 10 ** (decimals + 1))
    if abs(lhs_val - rhs_val) <= tol:
        return True
    try:
        return math.isclose(float(lhs_val), float(rhs_val), rel_tol=1e-12, abs_tol=1e-12)
    except (OverflowError, ValueError):
        return False


def _chain_agrees_with_rounding(candidate: str) -> bool:
    """True if a multi-equals chain (e.g. `4/3 * 2 = 8/3 = 2.67`) agrees at every adjacent step."""
    parts = [p.strip() for p in candidate.split("=")]
    if len(parts) < 3:
        return False
    for k in range(len(parts) - 1):
        pair = f"{parts[k]} = {parts[k + 1]}"
        try:
            a_k = _equation_agrees(pair)
        except (ValueError, ZeroDivisionError):
            a_k = False
        if not a_k and not _is_standard_decimal_rounding(pair):
            return False
    return True


def metamath_has_equation_error(resp: str) -> bool:
    """True iff `resp` contains a deterministic arithmetic equation hallucination."""
    if "=" not in resp:
        return False
    lines = resp.splitlines()
    for i, line in enumerate(lines):
        if "=" not in line:
            continue
        if _FM_APPROXIMATE.search(line) or (i > 0 and _FM_APPROXIMATE.search(lines[i - 1][-100:])):
            continue
        if "..." in line:
            continue
        cleaned = _THOUSANDS_COMMA_RE.sub("", line)
        cleaned = _ASCII_MUL_RE.sub(" * ", cleaned)
        cleaned = _DOLLAR_NUM_RE.sub("", cleaned)
        normalized = _FM_FRACTION.sub(r"(\1/\2)", cleaned.translate(_FM_MATH_TRANSLATE))
        for m in _FM_EQUATION.finditer(normalized):
            cand = m[0].rstrip(" .\t")
            if "=" not in cand or _FM_RIGHT_BOUNDARY.match(normalized, m.start() + len(cand)):
                continue
            prefix = normalized[: m.start()]
            pstrip = prefix.rstrip()
            if pstrip and pstrip[-1] in _FM_LEFT_OPERATOR:
                continue
            if _LEFT_RATIO_SKIP_RE.search(prefix):
                continue
            if cand.lstrip().startswith(("+", "-")) and _VAR_ADJ_LEFT_RE.search(pstrip):
                continue
            if _STACKED_DIV_RE.search(cand):
                continue
            if re.search(r"=\s*\$", line) and re.search(r"(?i)\bcents?\b", line):
                continue
            try:
                agrees = _equation_agrees(cand)
            except (ValueError, ZeroDivisionError):
                continue
            if not agrees and not _is_standard_decimal_rounding(cand) and not _chain_agrees_with_rounding(cand):
                return True
    return False


def metamath_hygiene_defect_reason(rtype: str, query: str, response: str) -> str | None:
    """Return deterministic 0-FLOP MetaMathQA hygiene defect category, or None if clean."""
    if not isinstance(response, str) or not isinstance(query, str):
        return "empty_stub"
    if response.count("####") > 1:
        return "multi_####"
    pre_hash = response.split("####", 1)[0].strip()
    if len(pre_hash) < 25:
        return "empty_stub"
    if rtype == "GSM_Rephrased" and not _METAMATH_INTERROGATIVE_RE.search(query):
        return "rephrased_no_q"
    prev_norm: str | None = None
    for raw_sent in _METAMATH_SENT_SPLIT_RE.split(response):
        norm = re.sub(r"\s+", " ", raw_sent.strip().lower())
        if not norm:
            continue
        if len(norm) >= 25 and norm == prev_norm:
            return "dup_sentence"
        prev_norm = norm
    return None


def _list_parquet_files_recursive(root: Path) -> list[Path]:
    """List *.parquet files under root, following symlinks safely with cycle protection."""
    if not root.exists():
        return []
    found: list[Path] = []
    seen_dirs: set[tuple[int, int]] = set()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        try:
            st = os.stat(dirpath)
        except OSError:
            dirnames[:] = []
            continue
        key = (st.st_dev, st.st_ino)
        if key in seen_dirs:
            dirnames[:] = []
            continue
        seen_dirs.add(key)
        dirnames.sort()
        for fname in filenames:
            if fname.endswith(".parquet"):
                candidate = Path(dirpath) / fname
                if candidate.is_file():
                    found.append(candidate)
    return sorted(found)


@cache
def _scan_clean_metamath_by_parent(base_dir_str: str) -> dict[str, dict[str, tuple[tuple[int, str, str], ...]]]:
    """Scan cached MetaMathQA parquets once, returning clean parent-grouped `(tier, tie, doc_key)` tuples."""
    import pyarrow.parquet as pq

    from tasks.gsm8k import GSM8K
    from tasks.gsm8k import extract_answer as extract_gsm8k_answer

    prev_env = os.environ.get("NANOCHAT_BASE_DIR")
    changed_env = prev_env != base_dir_str
    if changed_env:
        os.environ["NANOCHAT_BASE_DIR"] = base_dir_str
    try:
        gsm = GSM8K(subset="main", split="train")
        clean_parent_ans: dict[str, str] = {}
        for i in range(len(gsm)):
            d = gsm[i]
            if sft_partition(d) != "train" or gsm8k_reason(d) is not None:
                continue
            q = d["messages"][0]["content"].strip()
            parts = d["messages"][1]["content"]
            full_text = "".join(p["text"] for p in parts if p.get("type") == "text") if isinstance(parts, list) else str(parts)
            ans = extract_gsm8k_answer(full_text)
            if ans is not None:
                clean_parent_ans[q] = ans
    finally:
        if changed_env:
            if prev_env is None:
                os.environ.pop("NANOCHAT_BASE_DIR", None)
            else:
                os.environ["NANOCHAT_BASE_DIR"] = prev_env

    mm_root = Path(base_dir_str) / "task_data" / "meta-math--MetaMathQA"
    parquets = _list_parquet_files_recursive(mm_root)
    if not parquets:
        raise RuntimeError(f"MetaMathQA parquet cache not found under {mm_root}")

    by_parent_type: dict[str, dict[str, list[tuple[int, str, str]]]] = defaultdict(
        lambda: {"GSM_AnsAug": [], "GSM_Rephrased": []}
    )
    for ppath in parquets:
        pf = pq.ParquetFile(ppath)
        for batch in pf.iter_batches(batch_size=8192, columns=["type", "query", "original_question", "response"]):
            for row in batch.to_pylist():
                rtype = row["type"]
                if rtype not in ("GSM_AnsAug", "GSM_Rephrased"):
                    continue
                orig_q = (row.get("original_question") or "").strip()
                parent_ans = clean_parent_ans.get(orig_q)
                if parent_ans is None:
                    continue
                resp = row["response"]
                if "<<" in resp:
                    continue
                is_gpt3 = bool(ARITHMETIC_EQUATION_RE.search(resp))
                if not is_gpt3 and not BROAD_ARITH_RE.search(resp):
                    continue
                if not math_answers_match(extract_math_answer(resp), parent_ans):
                    continue
                if metamath_has_equation_error(resp):
                    continue
                if metamath_hygiene_defect_reason(rtype, row["query"], resp) is not None:
                    continue
                doc = {
                    "messages": [
                        {"role": "user", "content": row["query"]},
                        {"role": "assistant", "content": resp},
                    ]
                }
                if sft_partition(doc) != "train":
                    continue
                dk = doc_key(doc)
                tie = sha256(f"{orig_q}\0{dk}".encode()).hexdigest()
                tier = 0 if is_gpt3 else 1
                by_parent_type[orig_q][rtype].append((tier, tie, dk))

    frozen: dict[str, dict[str, tuple[tuple[int, str, str], ...]]] = {}
    for orig_q in sorted(by_parent_type.keys()):
        buckets = by_parent_type[orig_q]
        aug_map = {dk: (tier, tie) for tier, tie, dk in buckets["GSM_AnsAug"]}
        rep_map = {dk: (tier, tie) for tier, tie, dk in buckets["GSM_Rephrased"]}
        frozen[orig_q] = {
            "GSM_AnsAug": tuple(sorted((tier, tie, dk) for dk, (tier, tie) in aug_map.items())),
            "GSM_Rephrased": tuple(sorted((tier, tie, dk) for dk, (tier, tie) in rep_map.items())),
        }
    return frozen


@cache
def _all_clean_metamath_keys(base_dir_str: str) -> frozenset[str]:
    """Uncapped set of all deterministic-clean MetaMathQA train doc_keys."""
    by_parent = _scan_clean_metamath_by_parent(base_dir_str)
    out: set[str] = set()
    for buckets in by_parent.values():
        for _, _, dk in buckets["GSM_AnsAug"]:
            out.add(dk)
        for _, _, dk in buckets["GSM_Rephrased"]:
            out.add(dk)
    return frozenset(out)


@cache
def _approved_metamath_arith_keys(
    base_dir_str: str,
    max_per_parent: int = MAX_METAMATH_PER_PARENT,
) -> frozenset[str]:
    """Build deterministic doc_key set of parent-holdout-clean, equation-verified, per-parent-capped MetaMathQA rows."""
    by_parent_type = _scan_clean_metamath_by_parent(base_dir_str)
    valid_keys: set[str] = set()
    for orig_q in sorted(by_parent_type.keys()):
        buckets = by_parent_type[orig_q]
        aug = buckets["GSM_AnsAug"]
        rep = buckets["GSM_Rephrased"]
        picked: list[str] = []
        i_a = i_r = 0
        start_rep = (sha256(orig_q.encode()).digest()[0] & 1) == 1
        while len(picked) < max_per_parent and (i_a < len(aug) or i_r < len(rep)):
            a_tier = aug[i_a][0] if i_a < len(aug) else 99
            r_tier = rep[i_r][0] if i_r < len(rep) else 99
            if a_tier < r_tier:
                picked.append(aug[i_a][2])
                i_a += 1
            elif r_tier < a_tier:
                picked.append(rep[i_r][2])
                i_r += 1
            else:
                turn_rep = (len(picked) % 2 == 1) ^ start_rep
                if turn_rep and i_r < len(rep):
                    picked.append(rep[i_r][2])
                    i_r += 1
                elif i_a < len(aug):
                    picked.append(aug[i_a][2])
                    i_a += 1
                elif i_r < len(rep):
                    picked.append(rep[i_r][2])
                    i_r += 1
        valid_keys.update(picked)
    return frozenset(valid_keys)


def keep_metamath_parent_clean_arith(document: dict[str, Any], record: dict[str, Any] | None = None) -> bool:
    """Keep parent-holdout-clean, equation-verified, hygienic, per-parent-capped (<=2) MetaMathQA arithmetic rows."""
    if sft_partition(document) != "train":
        return False
    valid = _approved_metamath_arith_keys(str(get_base_dir()))
    if doc_key(document) not in valid:
        return False
    return _facade("rendered_sft_token_length", rendered_sft_token_length)(document) <= MAX_SFT_BPE_TOKENS


def keep_metamath_clean_pool_uncapped(document: dict[str, Any], record: dict[str, Any] | None = None) -> bool:
    """Keep any deterministic-clean MetaMathQA train row from the uncapped parent-clean pool."""
    if sft_partition(document) != "train":
        return False
    if doc_key(document) not in _all_clean_metamath_keys(str(get_base_dir())):
        return False
    return _facade("rendered_sft_token_length", rendered_sft_token_length)(document) <= MAX_SFT_BPE_TOKENS


def keep_metamath_qwen_selected(document: dict[str, Any], record: dict[str, Any] | None = None) -> bool:
    """prepare_data filter admitting ONLY deterministic-clean + Lane 5 Qwen-selected MetaMathQA doc_keys."""
    return _check_env_allowlist(document, "CS433_METAMATH_ALLOWLIST", "CS433_METAMATH_ALLOWLIST_SHA256") and keep_metamath_clean_pool_uncapped(document, record)


def _gsm8k_clean_call_count(document: dict[str, Any], record: dict[str, Any] | None = None) -> int | None:
    """Return exact count of verified binary-op calculator calls in a clean GSM8K trace, or None."""
    if not keep_gsm8k(document, record):
        return None
    msgs = document.get("messages")
    if not isinstance(msgs, list) or len(msgs) != 2 or not isinstance(msgs[1], dict):
        return None
    parts = msgs[1].get("content")
    if not isinstance(parts, list) or not parts or not isinstance(parts[-1], dict) or parts[-1].get("type") != "text":
        return None
    last_text = parts[-1].get("text")
    if not isinstance(last_text, str):
        return None
    label = _FINAL_LABEL.search(last_text)
    final = _sft_number(label[1]) if label else None
    if final is None:
        return None
    calls: list[tuple[str, str]] = []
    labels = 0
    for i, part in enumerate(parts):
        if not isinstance(part, dict):
            return None
        kind = part.get("type")
        if kind == "text":
            text = part.get("text")
            if not isinstance(text, str):
                return None
            labels += text.count("####")
            if _GSM8K_UNCALLED_BINOP_EQ_RE.search(text):
                return None
        elif kind == "python_output":
            if i == 0 or not isinstance(parts[i - 1], dict) or parts[i - 1].get("type") != "python":
                return None
        elif kind == "python":
            if i + 1 >= len(parts) or not isinstance(parts[i + 1], dict) or parts[i + 1].get("type") != "python_output":
                return None
            p_expr = part.get("text")
            p_out = parts[i + 1].get("text")
            if not isinstance(p_expr, str) or not isinstance(p_out, str):
                return None
            calls.append((p_expr, p_out))
        else:
            return None
    if labels != 1 or not calls:
        return None
    last_out = None
    for expr, out_text in calls:
        val = _sft_arithmetic(expr)
        out = _sft_number(out_text)
        if val is None or out is None or val != out:
            return None
        if _BINARY_OP.search(expr) is None:
            return None
        last_out = out
    if final != last_out:
        return None
    return len(calls)


def keep_gsm8k_1_2call_clean(document: dict[str, Any], record: dict[str, Any] | None = None) -> bool:
    """Deterministic GSM8K filter selecting clean 1- or 2-call calculator traces with zero mental-math bypass."""
    n_calls = _gsm8k_clean_call_count(document, record)
    return n_calls is not None and 1 <= n_calls <= 2


def keep_gsm8k_1call_clean(document: dict[str, Any], record: dict[str, Any] | None = None) -> bool:
    """Deterministic GSM8K filter selecting clean exact-1-call calculator traces with zero mental-math bypass."""
    return _gsm8k_clean_call_count(document, record) == 1


def keep_gsm8k_2call_clean(document: dict[str, Any], record: dict[str, Any] | None = None) -> bool:
    """Deterministic GSM8K filter selecting clean exact-2-call calculator traces with zero mental-math bypass."""
    return _gsm8k_clean_call_count(document, record) == 2


def keep_gsm8k_3plus_clean(document: dict[str, Any], record: dict[str, Any] | None = None) -> bool:
    """Deterministic GSM8K filter selecting clean 3+-call calculator traces with zero mental-math bypass."""
    n_calls = _gsm8k_clean_call_count(document, record)
    return n_calls is not None and n_calls >= 3
