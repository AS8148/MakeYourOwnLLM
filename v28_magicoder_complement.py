"""All V28 optional Magicoder originals outside the separate closed operations lane."""
from scripts.data_audit.catalog_contracts import keep_magicoder_complement
from v28_magicoder_closed import closed_magicoder_contract


def keep_remaining_magicoder(document, record):
    return keep_magicoder_complement(document, record) and closed_magicoder_contract(document) is None
