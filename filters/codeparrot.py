"""
Filter of the CodeParrot pretraining source `codeparrot_parsable` (configs/data/math_code.json).

Keeps a Python file only when it parses under the interpreter of the project (CPython 3.10,
.python-version). This drops Python 2 files (`print "x"`, `except E, e:`) and files with syntax
errors: the evaluation runs the model's programs with Python 3, so such files teach syntax the
model should not produce. The decision depends on the Python minor version, because the grammar
changes between versions.
"""

from filters.common import parse_python


def keep_parsable_python(document, record):
    """True when `ast.parse` accepts the file."""
    return parse_python(document) is not None
