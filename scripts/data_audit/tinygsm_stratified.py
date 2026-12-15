"""Frozen exclusive TinyGSM V21 coverage strata within V20 eligibility."""

import re

from scripts.data_audit.tinygsm_delivery import (
    keep_family_broad_averages_v20,
    keep_family_broad_other_v20,
)
from scripts.data_audit.tinygsm_trip_cost import has_trip_cost_defect

# Freeze the three V10 audit cues used by the preregistered projection. These
# are source routing predicates, not independent claims about math content.
_PERCENT = re.compile(r"%|\bpercent(?:age)?\b", re.IGNORECASE)
_WEIGHT = re.compile(r"\b(?:grams?|kilograms?|pounds?|ounces?|lbs?|kg|weight|weighs?|weighed)\b", re.IGNORECASE)
_CAPACITY = re.compile(r"\b(?:lit(?:re|er)s?|millilit(?:re|er)s?|gallons?|quarts?|pints?|mL)\b", re.IGNORECASE)


def _stratum(document):
    question = document["messages"][0]["content"].partition("\n")[2]
    question = " ".join(question.casefold().split()).removeprefix("student: ")
    if _PERCENT.search(question):
        return "percent"
    if _WEIGHT.search(question):
        return "weight"
    if _CAPACITY.search(question):
        return "capacity"
    return "remainder"


def _keep(document, record, parent, stratum):
    return _stratum(document) == stratum and parent(document, record) and not has_trip_cost_defect(document)


def keep_averages_percent_v21(document, record):
    return _keep(document, record, keep_family_broad_averages_v20, "percent")


def keep_averages_weight_v21(document, record):
    return _keep(document, record, keep_family_broad_averages_v20, "weight")


def keep_averages_capacity_v21(document, record):
    return _keep(document, record, keep_family_broad_averages_v20, "capacity")


def keep_averages_remainder_v21(document, record):
    return _keep(document, record, keep_family_broad_averages_v20, "remainder")


def keep_other_percent_v21(document, record):
    return _keep(document, record, keep_family_broad_other_v20, "percent")


def keep_other_weight_v21(document, record):
    return _keep(document, record, keep_family_broad_other_v20, "weight")


def keep_other_capacity_v21(document, record):
    return _keep(document, record, keep_family_broad_other_v20, "capacity")


def keep_other_remainder_v21(document, record):
    return _keep(document, record, keep_family_broad_other_v20, "remainder")
