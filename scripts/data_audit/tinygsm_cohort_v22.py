"""Frozen TinyGSM V22 cohorts on the approved, immutable V21 input shard."""

import ast
import json
import re
from fractions import Fraction
from hashlib import blake2b

from scripts.data_audit.tinygsm_delivery import (
    keep_family_broad_averages_v20,
    keep_family_broad_other_v20,
    keep_family_broad_pack_v20,
    keep_family_broad_recipe_v20,
)
from scripts.data_audit.tinygsm_families import (
    _broad_stratum_v18,
    _typed_prompt_key_v12,
)
from scripts.data_audit.tinygsm_stratified import _stratum
from scripts.data_audit.tinygsm_trip_cost import has_trip_cost_defect
from tasks.eval_suite import extract_program

_TECHNICAL = re.compile(
    r"\b(?:placeholder|code skeleton|not implemented|unimplemented|stub|notimplementederror)\b"
    r"|(?:return|use)\s+(?:none\b|ellipsis\b|\.\.\.)", re.IGNORECASE,
)
_NONCE = b"cs433-v22-cohort"

# Each cutoff identifies one normalized V21 document. The official builder
# deduplicates any raw copies that pass the filter.
_RECIPE = bytes.fromhex("022f097848c10669b012179015da17cb1e45121517d9558330e69432db03230f")
_AVERAGES = bytes.fromhex("0281dfb5b64667756a55d48c21c135343d2ea5e6160c32540b25886cd1dc2780")
_PACK = bytes.fromhex("0240b0d95d9133bca5110fd147ceac0cf1004ee9b2e09be8d4f21865357cf0b1")
_PERCENT = bytes.fromhex("02011d42108279cd66e829db8ccee222b1076e3761b5393953603ed9cb2f8a03")
_WEIGHT = bytes.fromhex("02f79d4a8a9e7aa067476f7893a13c81ce0763e0e863444502850e7718d26922")
_CAPACITY = bytes.fromhex("0295003ed6c82cc0eabcdbdeccbcff74a626bf67428c6d2cdec7ec9bcee6e93e")
_REMAINDER = bytes.fromhex("01ff659760fd9bf0e18a03f5d2154bcea2a76ffe1e663ffe02cd61a3b225db66")


def _fraction(value):
    if isinstance(value, Fraction):
        return {"fraction": [value.numerator, value.denominator]}
    raise TypeError(type(value))


def _cohort_rank(question):
    question = " ".join(question.split())
    family = _typed_prompt_key_v12(question)
    if family is None:
        data = b"prompt\0" + question.encode()
    else:
        data = b"family\0" + json.dumps(family, default=_fraction, ensure_ascii=False, separators=(",", ":")).encode()
    return blake2b(data, digest_size=32, person=_NONCE).digest()


def _has_ellipsis_stub(question, response):
    if "..." not in response or _TECHNICAL.search(question):
        return False
    try:
        body = ast.parse(extract_program(response)).body
    except (SyntaxError, ValueError, RecursionError):
        return False
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]
    if len(body) != 1 or not isinstance(fn := body[0], ast.FunctionDef) or fn.name != "solution":
        return False
    args = fn.args
    if (fn.decorator_list or getattr(fn, "type_params", ())
            or any((args.args, args.posonlyargs, args.kwonlyargs, args.vararg, args.kwarg))):
        return False
    if fn.returns is not None and not (isinstance(fn.returns, ast.Name) and fn.returns.id in ("int", "float")):
        return False
    statements = fn.body[int(ast.get_docstring(fn, clean=False) is not None):]
    if not statements or not isinstance(tail := statements[-1], ast.Return) or not isinstance(tail.value, ast.Name):
        return False
    bound = False
    for node in statements[:-1]:
        if (not isinstance(node, ast.Assign) or len(node.targets) != 1 or not isinstance(target := node.targets[0], ast.Name)
                or target.id == "__debug__" or not isinstance(node.value, ast.Constant)):
            return False
        if target.id == tail.value.id:
            bound = node.value.value is Ellipsis
    return bound


def _keep(document, record, parent, cutoff, lane, sublane=None):
    user, assistant = document["messages"]
    question = user["content"].partition("\n")[2]
    # Check the prompt's lane before looking up its family or inspecting the reference.
    if _broad_stratum_v18(question) != lane or (sublane is not None and _stratum(document) != sublane):
        return False
    return (_cohort_rank(question) <= cutoff and parent(document, record)
            and (sublane is None or not has_trip_cost_defect(document))
            and not _has_ellipsis_stub(question, assistant["content"]))


def keep_recipe_cohort_v22(document, record):
    return _keep(document, record, keep_family_broad_recipe_v20, _RECIPE, 0)


def keep_averages_remainder_cohort_v22(document, record):
    return _keep(document, record, keep_family_broad_averages_v20, _AVERAGES, 1, "remainder")


def keep_pack_cohort_v22(document, record):
    return _keep(document, record, keep_family_broad_pack_v20, _PACK, 2)


def keep_other_percent_cohort_v22(document, record):
    return _keep(document, record, keep_family_broad_other_v20, _PERCENT, 3, "percent")


def keep_other_weight_cohort_v22(document, record):
    return _keep(document, record, keep_family_broad_other_v20, _WEIGHT, 3, "weight")


def keep_other_capacity_cohort_v22(document, record):
    return _keep(document, record, keep_family_broad_other_v20, _CAPACITY, 3, "capacity")


def keep_other_remainder_cohort_v22(document, record):
    return _keep(document, record, keep_family_broad_other_v20, _REMAINDER, 3, "remainder")
