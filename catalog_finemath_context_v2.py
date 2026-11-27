"""Context-fit FineMath with a strict veto for proved cumulative-rate errors."""
from catalog_pt_full_capacity import keep_finemath_fit_exact
from scripts.data_audit.finemath_cumulative_rate import has_cumulative_rate_removal_proof


def keep_finemath_fit_exact_v2(document: str, record: dict) -> bool:
    """Keep an original only when it passes both the strict veto and existing route."""
    return not has_cumulative_rate_removal_proof(document) and keep_finemath_fit_exact(document, record)
