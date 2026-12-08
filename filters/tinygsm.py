"""
Filters of the TinyGSM SFT sources `tinygsm_train`, `tinygsm_linear`, `tinygsm_short_linear` and
`tinygsm_dev` (configs/data/math_code.json), and `tinygsm_agree` and `tinygsm_matched`
(configs/data/qwen_pilot.json).

A conversation (tasks/tinygsm.py) is a question in the `python_math` format and an assistant message
holding one ```python block with a function `solution()` that returns the answer.
- tinygsm_dev: a fixed share of the problems, held out to measure dev accuracy and dev loss;
- tinygsm_train: every other problem;
- tinygsm_linear: the problems of tinygsm_train whose program is linear (below);
- tinygsm_short_linear: the linear problems with at most MAX_SHORT_OPERATIONS binary operations;
- tinygsm_agree: the problems of tinygsm_train that an open-weight model did not judge wrong;
- tinygsm_matched: its control: as many problems dropped at random in each group of length and run.
All six drop the problems of the course exclusion list (filters/common.py) and the problems whose
program does not parse (rule (a) below): a reference answer that is not valid Python teaches
nothing and cannot be scored. Every other problem is in exactly one of tinygsm_train and
tinygsm_dev.

A program is linear when
  (a) it parses;
  (b) it is exactly one function `solution` without parameters or decorators (a return annotation
      is allowed), and nothing else at module level;
  (c) the body of the function is an optional docstring, then assignments to one plain name, then
      one final `return expression`. An assignment is `x = e`, `x: T = e` (the annotation is
      ignored: Python never evaluates annotations of local names) or `x += e`, `x -= e`, `x *= e`,
      `x /= e` on a name `x` assigned earlier (the same as `x = x + e`, ...);
  (d) every expression is built only from int and float literals, names assigned by an earlier
      statement, the binary operators + - * /, unary minus and parentheses;
  (e) evaluating the program exactly, with fractions.Fraction and float literals read as the
      decimals they were written as, raises no error (no division by zero).
The value returned is not a criterion. Such a program is a straight chain of arithmetic steps, the
form of a grade-school solution: no loops, branches, calls (`round()`, `int()`), imports, `//` or
`%`. Its binary operations are those of its expressions plus one per augmented assignment.

A program that is not linear gets one reason name of REJECTION_REASONS: the first rule it breaks,
with the function checked before its statements and the statements in order. The reasons are data
for the audit of a build, which counts documents per reason without reading them.

tinygsm_agree and tinygsm_matched are the sources of configs/data/qwen_pilot.json. They are
measured as SFT arms and are not part of the final recipe (runs/experiment.sh), which trains on
tinygsm_train. The judgment of the model is no rule that code can state, so keep_agree reads the
keys of the problems judged wrong from a committed list, JUDGED_WRONG_LIST, which
scripts/review_tinygsm_qwen.py writes with a record of the model, the question, the counts and
the data_flops of the selection (scripts/label_tinygsm_qwen.py made the labels). This list is the
one exception to our coding rule against lookup tables of specific problems, allowed because the
course rules allow a selection by an open-weight model run locally. The control tinygsm_matched
reads MATCHED_DROP_LIST, which the same script draws from those labels.
"""

import ast
import gzip
import math
import operator
import os
from fractions import Fraction
from functools import cache

from filters.common import in_course_exclusion_list, in_dev_split, parse_python
from nanochat.datapipe import doc_key
from nanochat.rl import message_text
from tasks.eval_suite import extract_program

# Exclusion list of nanochat/rl_exclude.json that holds TinyGSM documents.
COURSE_SOURCE = "tinygsm"
# 0.2% of the ~700K problems of the first shard is about 1,400 dev problems: a dev accuracy with a
# standard error of at most 1.3 points, at a negligible cost to the training data.
DEV_PER_THOUSAND = 2
# The bound of gsm8k_short (filters/gsm8k.py): the `gsm8k_easy` subset of the evaluation holds
# problems with at most 2 calculation steps (tasks/eval_suite.py).
MAX_SHORT_OPERATIONS = 2
# Rule (d): the binary operators a linear program may use, with their exact meaning on fractions.
# The same four are allowed in augmented assignments (`x += e`).
OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
# The keys (doc_key) of the problems judged wrong, one per line, at a path relative to the package.
JUDGED_WRONG_LIST = os.path.join("lists", "tinygsm_qwen_no.txt.gz")
# The keys that the control of the model drops, in the same format.
MATCHED_DROP_LIST = os.path.join("lists", "tinygsm_matched_drop.txt.gz")
# The folder of this package, where the filters find the lists.
FILTERS_DIR = os.path.dirname(os.path.abspath(__file__))
# Why a program is not linear, one name per broken rule of the module docstring.
REJECTION_REASONS = (
    "syntax error",  # (a)
    "not a single function",  # (b) imports, other functions or code at module level
    "function not named solution",  # (b)
    "function has arguments",  # (b)
    "function has decorators",  # (b)
    "no final return",  # (c) the last statement is not `return expression`
    "statement not allowed",  # (c) loops, branches, tuple or chained assignments, ...
    "call",  # (d) round(), int(), print(), ...
    "operator not allowed",  # (d) //, %, **, unary plus, also in augmented assignments
    "constant not a number",  # (d) strings, booleans, None, complex numbers, 1e400
    "expression not allowed",  # (d) comparisons, lists, attributes, subscripts, ...
    "name used before assignment",  # (d) also an augmented assignment to a new name
    "division by zero",  # (e)
    "expression too deep",  # (e) chains of thousands of operators exceed the recursion limit
)


class _NotLinear(Exception):
    """Raised at the first rule of a linear program that a program breaks; args[0] is the reason."""


# -----------------------------------------------------------------------------
# Linear programs


def assistant_program(conversation):
    """The program of the last assistant message: the content of its ```python block."""
    return extract_program(message_text(conversation["messages"][-1]["content"]))


def _is_docstring(statement):
    """True for a statement that is a bare string literal."""
    if not isinstance(statement, ast.Expr) or not isinstance(statement.value, ast.Constant):
        return False
    return isinstance(statement.value.value, str)


def _solution_statements(tree):
    """The statements of `solution` after its docstring, checked against rule (b) and the return."""
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise _NotLinear("not a single function")
    function = tree.body[0]
    args = function.args
    if function.name != "solution":
        raise _NotLinear("function not named solution")
    if args.posonlyargs or args.args or args.vararg or args.kwonlyargs or args.kwarg:
        raise _NotLinear("function has arguments")
    if function.decorator_list:
        raise _NotLinear("function has decorators")
    body = function.body[1:] if _is_docstring(function.body[0]) else function.body
    if not body or not isinstance(body[-1], ast.Return) or body[-1].value is None:
        raise _NotLinear("no final return")
    return body


def _literal_value(node):
    """
    The exact value of a number literal. A float is read as the decimal number it was written as,
    so `0.1` is exactly 1/10 and not the nearest binary float (3602879701896397/36028797018963968).
    repr() gives the shortest decimal that reads back as the same float, which is the literal's own
    value for any literal of at most 15 significant digits (doubles separate all such decimals).
    """
    if type(node.value) is int:  # `type is`, not isinstance: True and False are ints too
        return Fraction(node.value)
    if type(node.value) is float and math.isfinite(node.value):
        # A literal beyond the float range (1e400) reads as inf and is no grade-school number.
        return Fraction(repr(node.value))
    raise _NotLinear("constant not a number")


class _ExactRun:
    """Runs the statements of a linear program with fractions, counting its binary operations."""

    def __init__(self):
        self.values = {}  # name -> Fraction, the names assigned so far
        self.operations = 0

    def value(self, node):
        """The value of an expression under rule (d)."""
        if isinstance(node, ast.Constant):
            return _literal_value(node)
        if isinstance(node, ast.Name):
            if node.id not in self.values:
                raise _NotLinear("name used before assignment")
            return self.values[node.id]
        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, ast.USub):
                raise _NotLinear("operator not allowed")
            return -self.value(node.operand)
        if isinstance(node, ast.BinOp):
            if type(node.op) not in OPERATORS:
                raise _NotLinear("operator not allowed")
            left = self.value(node.left)
            right = self.value(node.right)
            self.operations += 1
            return OPERATORS[type(node.op)](left, right)
        if isinstance(node, ast.Call):
            raise _NotLinear("call")
        raise _NotLinear("expression not allowed")

    def assign(self, statement):
        """Run one statement before the return: an assignment of rule (c)."""
        if isinstance(statement, ast.Assign):
            if len(statement.targets) != 1 or not isinstance(statement.targets[0], ast.Name):
                raise _NotLinear("statement not allowed")
            self.values[statement.targets[0].id] = self.value(statement.value)
        elif isinstance(statement, ast.AnnAssign):
            if statement.value is None or not isinstance(statement.target, ast.Name):
                raise _NotLinear("statement not allowed")
            self.values[statement.target.id] = self.value(statement.value)
        elif isinstance(statement, ast.AugAssign):
            if not isinstance(statement.target, ast.Name):
                raise _NotLinear("statement not allowed")
            if type(statement.op) not in OPERATORS:
                raise _NotLinear("operator not allowed")
            name = statement.target.id
            if name not in self.values:
                raise _NotLinear("name used before assignment")
            right = self.value(statement.value)
            self.operations += 1
            self.values[name] = OPERATORS[type(statement.op)](self.values[name], right)
        else:
            raise _NotLinear("statement not allowed")


def _linear_check(program):
    """
    (reason, operations) of a program: reason is None when it is linear, else a name of
    REJECTION_REASONS; operations is its number of binary operations (None when not linear).
    """
    tree = parse_python(program)
    if tree is None:
        return "syntax error", None
    run = _ExactRun()
    try:
        statements = _solution_statements(tree)
        for statement in statements[:-1]:
            run.assign(statement)
        run.value(statements[-1].value)
    except _NotLinear as rejection:
        return rejection.args[0], None
    except ZeroDivisionError:
        return "division by zero", None
    except RecursionError:
        return "expression too deep", None
    return None, run.operations


def linear_rejection_reason(document):
    """None when the program of a conversation is linear, else a name of REJECTION_REASONS."""
    reason, _ = _linear_check(assistant_program(document))
    return reason


def linear_operations(document):
    """The number of binary operations of a linear program, None when the program is not linear."""
    _, operations = _linear_check(assistant_program(document))
    return operations


# -----------------------------------------------------------------------------
# Filters


def _in_train_split(document):
    """True for a problem outside the dev split and outside the course exclusion list."""
    if in_dev_split(document, DEV_PER_THOUSAND):
        return False
    return not in_course_exclusion_list(document, COURSE_SOURCE)


def _program_parses(document):
    """True when the assistant program parses (rule (a), the reason "syntax error" otherwise)."""
    return parse_python(assistant_program(document)) is not None


def keep_train(document, record):
    """True for a problem outside the dev split and the exclusion list, whose program parses."""
    return _in_train_split(document) and _program_parses(document)


def keep_linear(document, record):
    """True for a training problem whose program is linear (a linear program parses)."""
    return _in_train_split(document) and linear_rejection_reason(document) is None


def keep_short_linear(document, record):
    """True for a training problem with a linear program of at most MAX_SHORT_OPERATIONS steps."""
    if not _in_train_split(document):
        return False
    operations = linear_operations(document)
    return operations is not None and operations <= MAX_SHORT_OPERATIONS


@cache
def _listed_keys(path):
    """The keys of the list at `path`, read once per process."""
    assert os.path.exists(path), (
        f"{path} is missing: write it with python -m scripts.review_tinygsm_qwen write-list, "
        "after the labels of scripts/label_tinygsm_qwen.py"
    )
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return frozenset(f.read().split())


def _kept_and_not_listed(document, record, list_name):
    """True for a problem that keep_train keeps and whose key is not in the list `list_name`."""
    if not keep_train(document, record):
        return False
    return doc_key(document) not in _listed_keys(os.path.join(FILTERS_DIR, list_name))


def keep_agree(document, record):
    """True for a problem that keep_train keeps and that the model did not judge wrong."""
    return _kept_and_not_listed(document, record, JUDGED_WRONG_LIST)


def keep_matched(document, record):
    """True for a problem that keep_train keeps and that the control at equal length keeps."""
    return _kept_and_not_listed(document, record, MATCHED_DROP_LIST)


def keep_dev(document, record):
    """True for a problem in the dev split, outside the exclusion list, whose program parses."""
    if not in_dev_split(document, DEV_PER_THOUSAND):
        return False
    if in_course_exclusion_list(document, COURSE_SOURCE):
        return False
    return _program_parses(document)
