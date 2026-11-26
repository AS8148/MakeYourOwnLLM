"""Positive/reference MBPP partition from authorized raw fixtures, never course evaluation."""
from collections import defaultdict
from functools import cache
import ast
import re

from approved_catalog_contracts import _MARKER
from approved_mbpp_full_contracts import keep_reference
from tasks.mbpp import MBPP
from v28_positive_contracts import FAILED, assertion, check_examples, parsed, prepare_calculator

_PYTHON = re.compile(r'```python\n(.*?)\n```',re.S)
_UNBOUND_PARALLELOGRAM = re.compile(
    r'write a (?:python )?function to (?:calculate|caluclate) (?:the )?perimeter of a parallelogram\.',
    re.I)


def _content_pair(document):
    return tuple(m['content'] for m in document['messages'])


@cache
def _fixtures():
    # This uses the same catalog's explicitly authorized original physical splits.
    # Neither this source nor its filter opens the MBPP test split or an SFT holdout.
    task=MBPP(splits=('train','prompt','validation'))
    by=defaultdict(set)
    for i,r in enumerate(task.rows):
        by[_content_pair(task[i])].add(tuple(r['test_list']))
    return {key:next(iter(tests)) for key,tests in by.items() if len(tests)==1}


def full_fixture_agreement(document):
    q,a = _content_pair(document)
    # The bare prompt does not identify the two inputs. Adjacent side lengths
    # determine perimeter, but base and altitude do not: fixture agreement alone
    # cannot certify which problem is being taught.
    if _UNBOUND_PARALLELOGRAM.fullmatch(q.partition(_MARKER)[0]):
        return None
    tests = _fixtures().get((q,a),())
    if len(tests)<2 or not (m:=_PYTHON.fullmatch(a)):
        return None
    try:
        code=parsed(m[1]).body
        if len(code)!=1:
            return None
        # Validate the whole body even if every stored fixture falls on one path.
        fn=code[0]
        prepare_calculator(fn)
        cases=[]
        for source in tests:
            body=parsed(source).body
            if len(body)!=1 or not isinstance(body[0],ast.Assert) or body[0].msg is not None:
                return None
            cases.append(assertion(body[0]))
        if not (check:=check_examples(fn,cases)) or not check[0]:
            return None
        return check[1:]
    except FAILED:
        return None


def keep_affirmative(document,record):
    return keep_reference(document,record) and full_fixture_agreement(document) is not None


def keep_residual(document,record):
    return keep_reference(document,record) and full_fixture_agreement(document) is None
