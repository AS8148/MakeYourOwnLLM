"""Choose one unchanged TinyGSM reference per exact normalized prompt before splitting."""

import os
import re
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256

import pyarrow.parquet as pq

from nanochat.common import get_base_dir
from scripts.data_audit.tinygsm_filters import (
    _reference_integer,
    keep_consistent_numeric_tasks,
)
from scripts.data_audit.tinygsm_geometry import (
    _inverse_geometry,
    compare_geometry_reference,
    geometry_expected,
    geometry_integer,
    geometry_key,
)
from scripts.data_audit.tinygsm_verified import (
    _SPEED,
    NumericProof,
    _certifies_closed_role,
    _closed_role_expected,
    _dyadic_contract,
    _has_exact_dyadic_reference,
    _oracle,
    _oracle_v2,
    _oracle_v3,
    classify_numeric_proof,
    classify_numeric_proof_v2,
    classify_numeric_proof_v3,
    classify_numeric_proof_v4,
    classify_reference_format,
    has_additional_reference_defect,
    has_closed_role_defect,
)
from tasks.tinygsm import TinyGSM

_GEOMETRY = object()
_INVERSE = object()
_FRACTION = object()
_RECTANGLE_CM = re.compile(
    r"(?:Student: )?A rectangle has a length of ([1-9][0-9]{0,6}) (?:cm|centimeters) "
    r"and a width of ([1-9][0-9]{0,6}) (?:cm|centimeters)\. What is the perimeter of (?:the|this) rectangle\?",
    re.IGNORECASE,
)


def _rectangle_dimensions(question):
    if question.endswith(" rectangle?") and (match := _RECTANGLE_CM.fullmatch(question)):
        return int(match[1]), int(match[2])
    return None


def _typed_prompt_key(text, *, all_geometry):
    if text.endswith(" per hour?") and (match := _SPEED.fullmatch(text)):
        # Vehicle and wording do not change the dimensional calculation. Retain
        # both time slots, distance, and units rather than merging conversions.
        return ("speed", match["unit"].lower(), Fraction(match["distance"]),
                Fraction(match["hours"]), Fraction(match["minutes"] or 0))
    if all_geometry:
        if key := geometry_key(text):
            return key
    elif dimensions := _rectangle_dimensions(text):
        return "rectangle_cm", *dimensions
    return None


def _semantic_prompt_key(question, *, all_geometry=False):
    text = " ".join(question.split())
    return _typed_prompt_key(text, all_geometry=all_geometry) or sha256(text.encode()).digest()


def _geometry_value(question):
    if (expected := geometry_expected(question)) is not None:
        return expected
    if dimensions := _rectangle_dimensions(" ".join(question.split())):
        return 2 * sum(dimensions)
    return None


def _classify_geometry(document, expected_for):
    proof = classify_numeric_proof_v4(document)
    if proof != NumericProof.UNKNOWN:
        return proof
    user, assistant = document["messages"]
    if (expected := expected_for(user["content"].partition("\n")[2])) is None:
        return proof
    proof = compare_geometry_reference(expected, assistant["content"])
    return _GEOMETRY if proof == NumericProof.VERIFIED else proof


def _geometry_value_v9(question):
    return geometry_integer(geometry_key(question))


def _classify_v8(document):
    return _classify_geometry(document, _geometry_value)


def _classify_v9(document):
    return _classify_geometry(document, _geometry_value_v9)


def _classify_v10(document):
    proof = _classify_v9(document)
    if proof != NumericProof.UNKNOWN:
        return proof
    user, assistant = document["messages"]
    prompt = user["content"]
    if len(prompt) <= 512:
        return classify_reference_format(prompt.partition("\n")[2], assistant["content"])
    return proof


def _classify_v12(document):
    proof = _classify_v10(document)
    if proof != NumericProof.UNKNOWN:
        return proof
    user, assistant = document["messages"]
    if inverse := _inverse_geometry(user["content"].partition("\n")[2]):
        proof = compare_geometry_reference(inverse[1], assistant["content"])
        if proof == NumericProof.VERIFIED:
            return _INVERSE
    return proof


def _geometry_oracle(question, expected_for):
    target = _oracle_v3(question)
    if target is not None:
        return target
    expected = expected_for(question)
    return (Fraction(expected), False) if expected is not None else None



def _oracle_v8(question):
    return _geometry_oracle(question, _geometry_value)


def _oracle_v9(question):
    return _geometry_oracle(question, _geometry_value_v9)


def _semantic_prompt_key_v9(question):
    return _semantic_prompt_key(question, all_geometry=True)


def _oracle_v12(question):
    if inverse := _inverse_geometry(question):
        return Fraction(inverse[1]), False
    return _oracle_v9(question)


def _semantic_prompt_key_v12(question):
    if inverse := _inverse_geometry(question):
        return inverse[0]
    return _semantic_prompt_key_v9(question)


def _typed_prompt_key_v12(normalized_question):
    if inverse := _inverse_geometry(normalized_question):
        return inverse[0]
    return _typed_prompt_key(normalized_question, all_geometry=True)


_PROOFS = {
    4: (classify_numeric_proof, _oracle),
    5: (classify_numeric_proof_v2, _oracle_v2),
    6: (classify_numeric_proof_v3, _oracle_v3),
    7: (classify_numeric_proof_v4, _oracle_v3),
    8: (_classify_v8, _oracle_v8),
    9: (_classify_v9, _oracle_v9),
    10: (_classify_v10, _oracle_v9),
    12: (_classify_v12, _oracle_v12),
    13: (_classify_v12, _oracle_v12),
    18: (_classify_v12, _oracle_v12),
}


def _prompt_key(question):
    return sha256(" ".join(question.split()).encode()).digest()


_KEYS = {
    8: _semantic_prompt_key, 9: _semantic_prompt_key_v9, 10: _semantic_prompt_key_v9,
    12: _semantic_prompt_key_v12, 13: _semantic_prompt_key_v12, 18: _semantic_prompt_key_v12,
}


def _document_key(prompt, response):
    # Hash exact formatted messages; equivalent normalized prompts can have different eligibility.
    data = prompt.encode()
    key = sha256(len(data).to_bytes(8, "big"))
    key.update(data)
    key.update(response.encode())
    return key.digest()


def _eligible_proof(document, record, classify):
    if not keep_consistent_numeric_tasks(document, record):
        return None
    proof = classify(document)
    return proof if proof in (NumericProof.UNKNOWN, NumericProof.VERIFIED, _GEOMETRY, _INVERSE) else None


@dataclass(slots=True)
class _Family:
    first: bytes | None = None
    verified: bytes | None = None
    verified_value: int | None = None
    verified_kind: object | None = None
    answer: int | None = None
    conflict: bool = False
    proof_conflict: bool = False

    def add(self, document, proof, oracle):
        user, assistant = document["messages"]
        prompt, response = user["content"], assistant["content"]
        key = _document_key(prompt, response)
        if self.first is None:
            self.first = key
        if len(prompt) <= 512 or proof is _INVERSE:
            target = oracle(prompt.partition("\n")[2])
        else:
            target = None
        if proof in (NumericProof.VERIFIED, _GEOMETRY, _INVERSE):
            value = target[0].numerator
            if self.verified is None:
                self.verified, self.verified_value, self.verified_kind = key, value, proof
            elif value != self.verified_value:
                self.proof_conflict = True
        elif not (target and target[0] > 0 and target[0].denominator == 1):
            # An applicable oracle returning UNKNOWN already found the reference unsupported.
            value = _reference_integer(response)
            if value is not None:
                if self.answer is None:
                    self.answer = value
                elif value != self.answer:
                    self.conflict = True

    def selection(self):
        if self.proof_conflict:
            return None
        if self.verified is not None:
            return self.verified, self.verified_kind
        if not self.conflict and self.first is not None:
            return self.first, NumericProof.UNKNOWN
        return None


def _repeated_questions(parquet, key_for, fractions=None, roles=None):
    first, families, groups = {}, {}, defaultdict(list)
    for group in range(parquet.num_row_groups):
        questions = parquet.read_row_group(group, columns=["question"], use_threads=False).column(0)
        for row, question in enumerate(questions):
            text = question.as_py()
            key = key_for(text)
            if fractions is not None and (dyadic := _dyadic_contract(text)):
                fractions[group].append((row, *dyadic))
            if roles is not None and (contract := _closed_role_expected(text, with_key=True)):
                roles[group].append((row, key, *contract))
            if (family := families.get(key)) is None:
                # Pack the first locator into one integer; parquet row groups have fewer than 2**32 rows.
                prior = first.pop(key, None)
                if prior is None:
                    first[key] = (group << 32) | row
                    continue
                family = families[key] = _Family()
                groups[prior >> 32].append((prior & 0xffffffff, family))
            groups[group].append((row, family))
    return families, groups


def _apply_role_overlay(index, nominations):
    eligible = []
    winners = {}
    for native_key, role, digest, native, proved in nominations:
        if index.get(native_key, (digest, native)) != (digest, native):
            continue
        eligible.append((native_key, role, digest))
        if proved:
            priority = native != NumericProof.VERIFIED
            prior = winners.get(role)
            if prior is None or priority < prior[0]:
                winners[role] = (priority, digest)
    for native_key, role, digest in eligible:
        if (winner := winners.get(role)) is not None and digest != winner[1]:
            index[native_key] = None


def _identity(path):
    info = os.stat(path)
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@lru_cache(maxsize=1)
def _raw_path(base):
    return os.path.join(base or get_base_dir(), "task_data", "TinyGSM--TinyGSM", "00000.parquet")


@lru_cache(maxsize=1)
def _family_index(path, version):
    # Like the official Arrow task, this snapshot assumes the cached shard is
    # immutable throughout the CLI build sequence. Replace it in a fresh process.
    identity = _identity(path)
    classify, oracle = _PROOFS[version]
    fractions = defaultdict(list) if version == 13 else None
    roles = defaultdict(list) if version == 18 else None
    nominations = []
    winners = {}
    with pq.ParquetFile(path) as parquet:
        key_for = _KEYS.get(version, _prompt_key)
        families, groups = _repeated_questions(parquet, key_for, fractions, roles)
        task = TinyGSM.__new__(TinyGSM)
        # Groups are visited in physical order; each family's entries within a group
        # were appended in physical order, including the saved first occurrence.
        code_groups = groups.keys() | fractions.keys() if fractions is not None else groups.keys()
        if roles is not None:
            code_groups = code_groups | roles.keys()
        for group in sorted(code_groups):
            task.table = parquet.read_row_group(group, columns=["question", "code"], use_threads=False)
            for i, family in groups.get(group, ()):
                document = task.get_example(i)
                if (proof := _eligible_proof(document, document, classify)) is not None:
                    family.add(document, proof, oracle)
            if fractions is not None:
                for i, key, expected in fractions.get(group, ()):
                    if key in winners:
                        continue
                    document = task.get_example(i)
                    user, assistant = document["messages"]
                    response = assistant["content"]
                    if (_has_exact_dyadic_reference(response, expected)
                            and _eligible_proof(document, document, classify) == NumericProof.UNKNOWN
                            and _keep_broad_reference(document)):
                        winners[key] = (_document_key(user["content"], response), _FRACTION)
            if roles is not None:
                for i, native_key, key, expected in roles.get(group, ()):
                    document = task.get_example(i)
                    native = _eligible_proof(document, document, classify)
                    if native != NumericProof.VERIFIED and (
                        native != NumericProof.UNKNOWN or not _keep_broad_reference(document)
                        or not _keep_broad_v15_reference(document)
                    ):
                        continue
                    user, assistant = document["messages"]
                    response = assistant["content"]
                    nominations.append((native_key, key, _document_key(user["content"], response), native,
                                        _certifies_closed_role(response, expected)))
    if _identity(path) != identity:
        raise RuntimeError(f"TinyGSM shard changed during family indexing: {path}")
    winners.update((key, family.selection()) for key, family in families.items())
    if nominations:
        _apply_role_overlay(winners, nominations)
    return winners


def _family_proof(document, record, version=4):
    base = os.environ.get("NANOCHAT_BASE_DIR") or None
    if base is not None and not os.path.isabs(base):
        base = os.path.abspath(base)
    path = _raw_path(base)
    index = _family_index(path, version)
    user, assistant = document["messages"]
    prompt, response = user["content"], assistant["content"]
    key_for = _KEYS.get(version, _prompt_key)
    question = prompt.partition("\n")[2]
    if version == 13 and (dyadic := _dyadic_contract(question)) and (winner := index.get(dyadic[0])):
        # An agreeing original claims the typed family before official splitting.
        return winner[1] if winner[0] == _document_key(prompt, response) else None
    key = key_for(question)
    if key not in index:
        classify, _ = _PROOFS[version]
        return _eligible_proof(document, record, classify)
    choice = index[key]
    return choice[1] if choice is not None and choice[0] == _document_key(prompt, response) else None


def keep_family_verified(document, record):
    """Keep the shared family representative only when independently verified."""
    return _family_proof(document, record) == NumericProof.VERIFIED


def keep_family_broad(document, record):
    """Keep the shared family representative when no independent proof resolves it."""
    return _family_proof(document, record) == NumericProof.UNKNOWN


def keep_family_verified_v5(document, record):
    """Keep the verified representative under the expanded proof grammar."""
    return _family_proof(document, record, version=5) == NumericProof.VERIFIED


def keep_family_broad_v5(document, record):
    """Keep the broad representative under the expanded proof grammar."""
    return _family_proof(document, record, version=5) == NumericProof.UNKNOWN


def keep_family_verified_v6(document, record):
    """Keep verified representatives after the V6 quantity and premise checks."""
    return _family_proof(document, record, version=6) == NumericProof.VERIFIED


def keep_family_broad_v6(document, record):
    """Keep broad representatives after the V6 quantity and premise checks."""
    return _family_proof(document, record, version=6) == NumericProof.UNKNOWN


def keep_family_verified_v7(document, record):
    """Keep verified representatives after the V7 calendar contradiction check."""
    return _family_proof(document, record, version=7) == NumericProof.VERIFIED


def keep_family_broad_v7(document, record):
    """Keep broad representatives after the V7 calendar contradiction check."""
    return _family_proof(document, record, version=7) == NumericProof.UNKNOWN


def keep_family_verified_v8(document, record):
    """Keep independently verified non-geometry representatives."""
    return _family_proof(document, record, version=8) == NumericProof.VERIFIED


def keep_family_geometry_v8(document, record):
    """Keep independently verified geometry representatives."""
    return _family_proof(document, record, version=8) is _GEOMETRY


def keep_family_broad_v8(document, record):
    """Keep representatives outside either verified route."""
    return _family_proof(document, record, version=8) == NumericProof.UNKNOWN


def keep_family_verified_v9(document, record):
    """Keep independently verified non-geometry representatives."""
    return _family_proof(document, record, version=9) == NumericProof.VERIFIED


def keep_family_geometry_v9(document, record):
    """Keep one verified geometry reference per parsed operand family."""
    return _family_proof(document, record, version=9) is _GEOMETRY


def keep_family_broad_v9(document, record):
    """Keep representatives outside either verified route."""
    return _family_proof(document, record, version=9) == NumericProof.UNKNOWN


def keep_family_verified_v10(document, record):
    """Keep independently verified non-geometry representatives."""
    return _family_proof(document, record, version=10) == NumericProof.VERIFIED


def keep_family_geometry_v10(document, record):
    """Keep one verified geometry reference per parsed operand family."""
    return _family_proof(document, record, version=10) is _GEOMETRY


def keep_family_broad_v10(document, record):
    """Keep broad representatives after the V10 scalar contract checks."""
    return _family_proof(document, record, version=10) == NumericProof.UNKNOWN


def keep_family_broad_v11(document, record):
    """Exclude proved V10 broad defects without electing replacement family members."""
    return keep_family_broad_v10(document, record) and _keep_broad_reference(document)


def _keep_broad_reference(document):
    user, assistant = document["messages"]
    prompt = user["content"]
    return len(prompt) > 512 or not has_additional_reference_defect(
        prompt.partition("\n")[2], assistant["content"],
    )


def keep_family_inverse_v12(document, record):
    """Keep one independently verified reference per integral inverse-geometry key."""
    return _family_proof(document, record, version=12) is _INVERSE


def keep_family_broad_v12(document, record):
    """Keep the remaining broad representatives and retain the V11 defect exclusions."""
    return _family_proof(document, record, version=12) == NumericProof.UNKNOWN and _keep_broad_reference(document)


def keep_family_fraction_v13(document, record):
    """Keep the earliest exact original for each independently verified dyadic key."""
    return _family_proof(document, record, version=13) is _FRACTION


def keep_family_broad_v13(document, record):
    """Preserve V12 broad selection outside promoted dyadic families."""
    return _family_proof(document, record, version=13) == NumericProof.UNKNOWN and _keep_broad_reference(document)


def keep_family_broad_v15(document, record):
    """Subtract proved closed-role errors without electing a new representative."""
    return keep_family_broad_v12(document, record) and _keep_broad_v15_reference(document)


def _keep_broad_v15_reference(document):
    user, assistant = document["messages"]
    return not has_closed_role_defect(user["content"].partition("\n")[2], assistant["content"])


_V18_BROAD_PATTERNS = (
    r"\b(?:recipes?|cups?|bakes?|baked|baking|cook|cooks|cooked|cooking|ingredients?|flour|sugar)\b",
    r"\b(?:average|mean|median|mode)\b",
    r"\b(?:packs?|packages?|dozens?|remainders?|left over|leftover|whole (?:number|items?)|rounded up)\b",
)
_V18_BROAD_CUES = tuple(re.compile(pattern, re.IGNORECASE) for pattern in _V18_BROAD_PATTERNS)
_V18_ASCII_BROAD_CUES = tuple(re.compile(pattern, re.ASCII) for pattern in _V18_BROAD_PATTERNS)


def _broad_stratum_v18(question):
    question = " ".join(question.casefold().split()).removeprefix("student: ")
    # ASCII is already lowercase after casefold; keep Unicode regex semantics otherwise.
    cues = _V18_ASCII_BROAD_CUES if question.isascii() else _V18_BROAD_CUES
    for i, cue in enumerate(cues):
        if cue.search(question):
            return i
    return len(cues)


def keep_family_verified_v18(document, record):
    return _family_proof(document, record, version=18) == NumericProof.VERIFIED


def _keep_family_broad_v18(document, record, stratum):
    question = document["messages"][0]["content"].partition("\n")[2]
    return (_broad_stratum_v18(question) == stratum
            and _family_proof(document, record, version=18) == NumericProof.UNKNOWN
            and _keep_broad_reference(document) and _keep_broad_v15_reference(document))


def keep_family_broad_recipe_v18(document, record):
    return _keep_family_broad_v18(document, record, 0)


def keep_family_broad_averages_v18(document, record):
    return _keep_family_broad_v18(document, record, 1)


def keep_family_broad_pack_v18(document, record):
    return _keep_family_broad_v18(document, record, 2)


def keep_family_broad_other_v18(document, record):
    return _keep_family_broad_v18(document, record, 3)
