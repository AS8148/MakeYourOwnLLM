"""Behaviour of the CodeParrot filter (filters/codeparrot.py) on small hand-written files."""

import warnings

from filters.codeparrot import keep_parsable_python

PYTHON3_FILE = '''import sys


def greet(name):
    """Print a greeting."""
    print(f"hello {name}")


if __name__ == "__main__":
    greet(sys.argv[1])
'''


def test_codeparrot_keeps_python3_file():
    assert keep_parsable_python(PYTHON3_FILE, {"content": PYTHON3_FILE})


def test_codeparrot_drops_python2_print_statement():
    assert not keep_parsable_python('print "x"\n', None)


def test_codeparrot_drops_python2_except_clause():
    program = "try:\n    pass\nexcept ValueError, e:\n    pass\n"
    assert not keep_parsable_python(program, None)


def test_codeparrot_drops_truncated_file():
    assert not keep_parsable_python("def area(width, height):\n    return (width *\n", None)


def test_codeparrot_drops_file_with_null_byte():
    assert not keep_parsable_python("x = 1\x00\n", None)


def test_codeparrot_keeps_invalid_escape_even_when_warnings_are_errors():
    program = 'import re\npattern = re.compile("\\d+")\n'
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert keep_parsable_python(program, None)
