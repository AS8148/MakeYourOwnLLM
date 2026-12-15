"""Opt-in selection for TinyGSM programs truncated by nested code fences."""

import ast

from scripts.data_audit.tinygsm_bounds import keep_family_broad_other_v19
from scripts.data_audit.tinygsm_count_savings import (
    keep_family_broad_pack_v19,
    keep_family_broad_recipe_v19,
)
from scripts.data_audit.tinygsm_families import keep_family_broad_averages_v18
from scripts.data_audit.tinygsm_train_arithmetic import has_train_arithmetic_defect
from tasks.eval_suite import extract_program

_OPEN = "```python\n"
_CLOSE = "\n```"


def has_nested_fence_delivery_defect(response):
    """Prove a syntax error in the official extraction, not merely an embedded fence."""
    if (len(response) > 8192 or not response.startswith(_OPEN) or not response.endswith(_CLOSE)
            or response.find("```", len(_OPEN), len(response) - len(_CLOSE)) < 0):
        return False
    try:
        ast.parse(extract_program(response))
    except SyntaxError:
        return True
    except (ValueError, RecursionError):
        return False
    return False


def _keeps_delivery(document):
    return not has_nested_fence_delivery_defect(document["messages"][1]["content"])


def keep_family_broad_recipe_v20(document, record):
    return keep_family_broad_recipe_v19(document, record) and _keeps_delivery(document)


def keep_family_broad_averages_v20(document, record):
    return keep_family_broad_averages_v18(document, record) and _keeps_delivery(document)


def keep_family_broad_pack_v20(document, record):
    return (keep_family_broad_pack_v19(document, record) and _keeps_delivery(document)
            and not has_train_arithmetic_defect(document))


def keep_family_broad_other_v20(document, record):
    return (keep_family_broad_other_v19(document, record) and _keeps_delivery(document)
            and not has_train_arithmetic_defect(document))
