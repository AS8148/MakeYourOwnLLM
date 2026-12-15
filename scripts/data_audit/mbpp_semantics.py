"""Static witnesses for a few explicit MBPP contracts; unsupported shapes are kept."""

import ast
import itertools
import math
import re

from tasks.eval_suite import extract_program

_PROMPT = re.compile(r"write a (?:python )?function to (.+)\.", re.IGNORECASE)
_LITERAL_SEARCH = re.compile(
    r"search a literals? string in a string and also find the location within the original string "
    r"where the pattern occurs(?: by using regex)?",
)
_TEST_CALL = re.compile(r"assert ([A-Za-z_][A-Za-z_0-9]*)\(")
_MONTHS_WITH_31_DAYS = frozenset({"January", "March", "May", "July", "August", "October", "December"})
_ONE_PARITY = re.compile(r"check whether every (?P<parity>even|odd) index contains (?P=parity) numbers of a given list")
_TERMINAL_REGEX = {
    "write a function that matches a string that has an 'a' followed by anything, ending in 'b'.": (
        "a.*?b$", "search", "Found a match!", "Not matched!",
    ),
    "write a function that matches a string that has an 'a' followed by anything, ending in 'b' by using regex.": (
        "a.*?b$", "search", "Found a match!", "Not matched!",
    ),
    "write a function to check for a number at the end of a string.": (".*[0-9]$", "match", True, False),
    "write a function to check whether the given string is ending with only alphanumeric characters or not using regex.": (
        "[a-zA-z0-9]$", "search", "Accept", "Discard",
    ),
}


def _name(node, name):
    return isinstance(node, ast.Name) and node.id == name


def _call(node, name, arity):
    return isinstance(node, ast.Call) and _name(node.func, name) and len(node.args) == arity and not node.keywords


def _plain_function(answer):
    try:
        tree = ast.parse(extract_program(answer))
    except (SyntaxError, ValueError, RecursionError):
        return None, []
    functions = [stmt for stmt in tree.body if isinstance(stmt, ast.FunctionDef)]
    if len(functions) != 1:
        return None, []
    fn = functions[0]
    if fn.decorator_list or getattr(fn, "type_params", ()) or any((fn.args.posonlyargs, fn.args.kwonlyargs, fn.args.vararg, fn.args.kwarg, fn.args.defaults)):
        return None, []
    if fn.returns is not None or any(arg.annotation is not None for arg in fn.args.args):
        return None, []
    return fn, tree.body


def _assigned(statement):
    if isinstance(statement, ast.Assign) and len(statement.targets) == 1 and isinstance(statement.targets[0], ast.Name):
        return statement.targets[0].id, statement.value
    return None, None


def _minimum_operand(node, source):
    if not _call(node, "min", 1):
        return None
    arg = node.args[0]
    if _name(arg, source):
        return "lexicographic"
    if not isinstance(arg, ast.GeneratorExp) or len(arg.generators) != 1:
        return None
    step = arg.generators[0]
    if not isinstance(step.target, ast.Name) or not _name(step.iter, source) or step.ifs or step.is_async:
        return None
    target = step.target.id
    if _name(arg.elt, target):
        return "lexicographic"
    if target != "len" and _call(arg.elt, "len", 1) and _name(arg.elt.args[0], target):
        return "length"
    return None


def _min_length_defect(fn, module):
    if len(module) != 1 or len(fn.args.args) != 1 or len(fn.body) != 3 or not isinstance(fn.body[-1], ast.Return):
        return False
    source = fn.args.args[0].arg
    if source in ("min", "len"):
        return False
    assignment_roles = {}
    for stmt in fn.body[:2]:
        name, value = _assigned(stmt)
        role = _minimum_operand(value, source)
        if name is None or name in ("min", "len", source) or role is None:
            return False
        assignment_roles[name] = role
    value = fn.body[-1].value
    # [[0, 1], [2]] has one unique shortest row, but lexicographic min returns [0, 1].
    return (isinstance(value, ast.Tuple) and len(value.elts) == 2
            and all(isinstance(node, ast.Name) for node in value.elts)
            and [assignment_roles.get(node.id) for node in value.elts] == ["length", "lexicographic"])


def _reversal_defect(fn, module):
    if len(module) != 1 or len(fn.args.args) != 1 or len(fn.body) != 2:
        return False
    source = fn.args.args[0].arg
    loop, result = fn.body
    if (not isinstance(loop, ast.For) or not isinstance(loop.target, ast.Name) or loop.target.id == source
            or not _name(loop.iter, source) or loop.orelse or len(loop.body) != 1
            or not isinstance(result, ast.Return) or not _name(result.value, source)):
        return False
    stmt = loop.body[0]
    if not isinstance(stmt, ast.Expr) or not isinstance(call := stmt.value, ast.Call):
        return False
    # Descending sort leaves an already descending list intact instead of reversing it.
    return (isinstance(call.func, ast.Attribute) and _name(call.func.value, loop.target.id) and call.func.attr == "sort"
            and not call.args and len(call.keywords) == 1 and call.keywords[0].arg == "reverse"
            and isinstance(call.keywords[0].value, ast.Constant) and call.keywords[0].value.value is True)


def _literal_search_defect(fn, module):
    if len(fn.args.args) != 2 or len(fn.body) != 4:
        return False
    imports = 0
    for stmt in module:
        if stmt is fn:
            continue
        if isinstance(stmt, ast.Import) and len(stmt.names) == 1 and stmt.names[0].name == "re" and stmt.names[0].asname is None:
            imports += 1
        else:
            name, value = _assigned(stmt)
            if name in (None, "re", fn.name) or not isinstance(value, ast.Constant) or type(value.value) is not str:
                return False
    parameters = {arg.arg for arg in fn.args.args}
    match_name, search = _assigned(fn.body[0])
    if (imports != 1 or "re" in parameters or match_name in (None, "re") or match_name in parameters
            or not isinstance(search, ast.Call) or not isinstance(search.func, ast.Attribute)
            or not _name(search.func.value, "re") or search.func.attr != "search"
            or search.keywords or len(search.args) != 2
            or not all(isinstance(arg, ast.Name) for arg in search.args) or {arg.id for arg in search.args} != parameters):
        return False
    spans = []
    for stmt, method in zip(fn.body[1:3], ("start", "end")):
        name, call = _assigned(stmt)
        if (name in (None, match_name) or name in spans or not isinstance(call, ast.Call) or call.args or call.keywords
                or not isinstance(call.func, ast.Attribute) or not _name(call.func.value, match_name) or call.func.attr != method):
            return False
        spans.append(name)
    result = fn.body[-1]
    if not isinstance(result, ast.Return) or not isinstance(result.value, ast.Tuple):
        return False
    parts = result.value.elts
    if len(parts) == 3:
        first = parts[0]
        if (not isinstance(first, ast.Attribute) or first.attr != "pattern" or not isinstance(first.value, ast.Attribute)
                or first.value.attr != "re" or not _name(first.value.value, match_name)):
            return False
        parts = parts[1:]
    # For pattern 'a.b' and text 'axb a.b', the raw regex matches at 0 rather than 4.
    return len(parts) == 2 and all(_name(node, name) for node, name in zip(parts, spans))


def _bool_return(body, value):
    return (len(body) == 1 and isinstance(body[0], ast.Return) and isinstance(body[0].value, ast.Constant)
            and body[0].value.value is value)


def _month_defect(fn, module):
    if len(module) != 1 or len(fn.args.args) != 1 or len(fn.body) != 1 or not isinstance(branch := fn.body[0], ast.If):
        return False
    if not _bool_return(branch.body, True) or not _bool_return(branch.orelse, False):
        return False
    if not isinstance(branch.test, ast.BoolOp) or not isinstance(branch.test.op, ast.Or):
        return False
    source = fn.args.args[0].arg
    accepted = set()
    for test in branch.test.values:
        if (not isinstance(test, ast.Compare) or not _name(test.left, source) or len(test.ops) != 1
                or not isinstance(test.ops[0], ast.Eq) or not isinstance(value := test.comparators[0], ast.Constant)
                or type(value.value) is not str):
            return False
        accepted.add(value.value)
    return not _MONTHS_WITH_31_DAYS.issubset(accepted)


def has_semantic_defect(prompt, answer):
    """Recognize exact intents, then prove a counterexample from supported AST shapes only."""
    question, separator, test = prompt.partition("\nYour code should pass this test:\n")
    if not separator:
        return False
    match = _PROMPT.fullmatch(question)
    if not match:
        return False
    intent = match[1].lower()
    if intent == "find the list of lists with minimum length":
        proof = _min_length_defect
    elif intent == "reverse each list in a given list of lists":
        proof = _reversal_defect
    elif intent == "check whether the given month name contains 31 days or not":
        proof = _month_defect
    elif _LITERAL_SEARCH.fullmatch(intent):
        proof = _literal_search_defect
    else:
        return False
    return _matches_proof(answer, test, proof)


def _matches_proof(answer, test, proof):
    entry = _TEST_CALL.match(test)
    if entry is None or len(answer) > 4096:
        return False
    function, module = _plain_function(answer)
    return function is not None and function.name == entry[1] and proof(function, module)


def _integer(node, value):
    return isinstance(node, ast.Constant) and type(node.value) is int and node.value == value


def _increment(node, name):
    return (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add)
            and _name(node.left, name) and _integer(node.right, 1))


def _squared(node, name):
    return (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult)
            and _name(node.left, name) and _name(node.right, name))


def _omitted_zero_square(fn, module):
    if len(module) != 1 or len(fn.args.args) != 2 or len(fn.body) != 3:
        return False
    low, high = (arg.arg for arg in fn.args.args)
    init, loop, result = fn.body
    out, empty = _assigned(init)
    if (out is None or not isinstance(empty, ast.List) or empty.elts or not isinstance(loop, ast.For)
            or not isinstance(loop.target, ast.Name) or loop.orelse or not _call(loop.iter, "range", 2)
            or not _name(loop.iter.args[0], low) or not (_name(loop.iter.args[1], high) or _increment(loop.iter.args[1], high))
            or len(loop.body) not in (2, 3) or not isinstance(result, ast.Return) or not _name(result.value, out)):
        return False
    item = loop.target.id
    root, initial = _assigned(loop.body[0])
    trial = loop.body[1]
    if (root is None or len({low, high, out, item, root, "range"}) != 6 or not _integer(initial, 1)
            or not isinstance(trial, ast.While) or trial.orelse or len(trial.body) != 2):
        return False
    bound = trial.test
    if (not isinstance(bound, ast.Compare) or not _squared(bound.left, root) or len(bound.ops) != 1
            or not isinstance(bound.ops[0], ast.LtE) or not _name(bound.comparators[0], item)):
        return False
    branch, advance = trial.body
    if not isinstance(branch, ast.If) or branch.orelse or len(branch.body) != 1:
        return False
    test = branch.test
    if (not isinstance(test, ast.Compare) or not _squared(test.left, root) or len(test.ops) != 1
            or not isinstance(test.ops[0], ast.Eq) or not _name(test.comparators[0], item)):
        return False
    append = branch.body[0]
    if (not isinstance(append, ast.Expr) or not isinstance(call := append.value, ast.Call)
            or not isinstance(call.func, ast.Attribute) or not _name(call.func.value, out)
            or call.func.attr != "append" or len(call.args) != 1 or not _name(call.args[0], item) or call.keywords):
        return False
    name, value = _assigned(advance)
    if name != root or not _increment(value, root):
        return False
    if len(loop.body) == 3:
        name, value = _assigned(loop.body[2])
        if name != item or not _increment(value, item):
            return False
    # On (-2, 2), 0 is interior regardless of endpoint convention, but 1*1 <= 0 is false.
    return True


def _clips_dictionary_sums(fn, module):
    if len(module) != 2 or module[1] is not fn or len(fn.args.args) != 2 or len(fn.body) not in (1, 2):
        return False
    imported = module[0]
    if (not isinstance(imported, ast.ImportFrom) or imported.level or imported.module != "collections"
            or len(imported.names) != 1 or imported.names[0].name != "Counter" or imported.names[0].asname):
        return False
    inputs = {arg.arg for arg in fn.args.args}
    result = fn.body[-1]
    if "Counter" in inputs or fn.name == "Counter" or not isinstance(result, ast.Return):
        return False
    expr = result.value
    if len(fn.body) == 2:
        name, expr = _assigned(fn.body[0])
        if name is None or name in inputs or name == "Counter" or not _name(result.value, name):
            return False
    if not isinstance(expr, ast.BinOp) or not isinstance(expr.op, ast.Add):
        return False
    left, right = expr.left, expr.right
    # Counter addition drops zero and negative counts; plain signed dictionary sums do not.
    return (_call(left, "Counter", 1) and _call(right, "Counter", 1)
            and isinstance(left.args[0], ast.Name) and isinstance(right.args[0], ast.Name)
            and {left.args[0].id, right.args[0].id} == inputs)


def has_additional_semantic_defect(prompt, answer):
    """Recognize explicit numeric ranges and signed shared-key sums without changing v6."""
    question, separator, test = prompt.partition("\nYour code should pass this test:\n")
    if not separator or not (match := _PROMPT.fullmatch(question)):
        return False
    intent = match[1].lower()
    if intent == "find perfect squares between two given numbers":
        return _matches_proof(answer, test, _omitted_zero_square)
    if intent == "combine two dictionaries by adding values for common keys":
        return _matches_proof(answer, test, _clips_dictionary_sums)
    return False


def _mod_two(node):
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod) and _integer(node.right, 2):
        return node.left
    return None


def _constrains_unasked_parity(fn, module):
    if len(module) != 1 or len(fn.args.args) != 1 or len(fn.body) != 1 or not isinstance(ret := fn.body[0], ast.Return):
        return False
    args = fn.args.args[0].arg
    if {args, fn.name} & {"all", "range", "len"} or not _call(ret.value, "all", 1):
        return False
    gen = ret.value.args[0]
    if not isinstance(gen, ast.GeneratorExp) or len(gen.generators) != 1:
        return False
    loop = gen.generators[0]
    if (not isinstance(loop.target, ast.Name) or loop.target.id == args or loop.ifs or loop.is_async
            or not _call(loop.iter, "range", 1) or not _call(loop.iter.args[0], "len", 1)
            or not _name(loop.iter.args[0].args[0], args)):
        return False
    condition = gen.elt
    if not isinstance(condition, ast.Compare) or len(condition.ops) != 1 or not isinstance(condition.ops[0], ast.Eq):
        return False
    left, right = _mod_two(condition.left), _mod_two(condition.comparators[0])
    index = loop.target.id
    if _name(left, index):
        left, right = right, left
    # Checking parity correspondence at all indices rejects [2, 2] for even-only
    # and [1, 3] for odd-only despite satisfying the requested condition.
    return (isinstance(left, ast.Subscript) and _name(left.value, args) and _name(left.slice, index)
            and _name(right, index))


def has_index_parity_defect(prompt, answer):
    """Match only a selected-index contract implemented with an unrestricted parity check."""
    question, separator, test = prompt.partition("\nYour code should pass this test:\n")
    match = _PROMPT.fullmatch(question) if separator else None
    return bool(match and _ONE_PARITY.fullmatch(match[1].lower())
                and _matches_proof(answer, test, _constrains_unasked_parity))


def _attribute_call(node, owner, method, arity):
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and _name(node.func.value, owner) and node.func.attr == method
            and len(node.args) == arity and not node.keywords)


def _returns_constant(body, expected):
    return (len(body) == 1 and isinstance(body[0], ast.Return) and isinstance(value := body[0].value, ast.Constant)
            and type(value.value) is type(expected) and value.value == expected)


def _uses_terminal_dollar(fn, module, pattern, method, positive, negative):
    if len(fn.args.args) != 1 or len(module) not in (2, 3) or module[-1] is not fn:
        return False
    source = fn.args.args[0].arg
    imported = module[0]
    if (source in ("re", fn.name) or fn.name == "re" or not isinstance(imported, ast.Import)
            or len(imported.names) != 1 or imported.names[0].name != "re" or imported.names[0].asname):
        return False
    if len(fn.body) not in (1, 2) or not isinstance(branch := fn.body[-1], ast.If):
        return False
    if not _returns_constant(branch.body, positive) or not _returns_constant(branch.orelse, negative):
        return False

    bindings = module[1:-1] + fn.body[:-1]
    if len(bindings) != 1:
        return False
    name, expression = _assigned(bindings[0])
    if name in (None, "re", source, fn.name):
        return False
    condition = branch.test
    if method == "search":
        if (not _attribute_call(condition, "re", "search", 2) or not _name(condition.args[0], name)
                or not _name(condition.args[1], source)):
            return False
    else:
        if (len(module) != 2 or not _attribute_call(condition, name, "match", 1)
                or not _name(condition.args[0], source) or not _attribute_call(expression, "re", "compile", 1)):
            return False
        expression = expression.args[0]
    # These fixed patterns all accept a positive witness just before a final newline.
    return isinstance(expression, ast.Constant) and type(expression.value) is str and expression.value == pattern


def has_complete_string_ending_defect(prompt, answer):
    """Find proven `$` matches before a newline for explicit complete-string ending tasks."""
    question, separator, test = prompt.partition("\nYour code should pass this test:\n")
    signature = _TERMINAL_REGEX.get(question.lower()) if separator else None
    return signature is not None and _matches_proof(
        answer, test, lambda fn, module: _uses_terminal_dollar(fn, module, *signature),
    )


_JUMP_COUNT = "check for the number of jumps required of given length to reach a point of form (d, 0) from origin in a 2d plane"
_DISTINCT_LIST_COUNT = re.compile(r"count (?:the )?number of unique lists within a list")


def _visible_literal_assertion(test, arity):
    if len(test) > 4096:
        return None
    try:
        body = ast.parse(test).body
        if len(body) != 1 or not isinstance(statement := body[0], ast.Assert) or statement.msg is not None:
            return None
        if not (isinstance(comparison := statement.test, ast.Compare) and len(comparison.ops) == 1
                and isinstance(comparison.ops[0], ast.Eq) and isinstance(call := comparison.left, ast.Call)
                and isinstance(call.func, ast.Name) and not call.keywords and len(call.args) == arity):
            return None
        return [ast.literal_eval(arg) for arg in call.args], ast.literal_eval(comparison.comparators[0])
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return None


def has_visible_count_contract_defect(prompt):
    """Detect literal assertions incompatible with an explicitly requested cardinality."""
    question, separator, test = prompt.partition("\nYour code should pass this test:\n")
    if not separator or not (match := _PROMPT.fullmatch(question)):
        return False
    contract = match[1].lower()
    jumps = contract == _JUMP_COUNT
    if not jumps and not _DISTINCT_LIST_COUNT.fullmatch(contract):
        return False
    if (literal := _visible_literal_assertion(test, 3 if jumps else 1)) is None:
        return False
    args, expected = literal
    if jumps:
        return (all(type(value) is int and value > 0 for value in args) and type(expected) is float
                and math.isfinite(expected) and not expected.is_integer())
    return (type(args[0]) is list and bool(args[0]) and all(type(row) is list for row in args[0])
            and type(expected) is dict and bool(expected)
            and all(type(count) is int and count > 0 for count in expected.values()))


_NESTED_TUPLE = "concatenate the given two tuples to a nested tuple"
_COLUMN_TUPLES = "flatten the given tuple matrix into the tuple list with each tuple representing each column"
_DECREASING = "check whether a sequence of numbers has a decreasing trend or not"


def has_visible_structure_contract_defect(prompt):
    """Detect literal assertions incompatible with an explicit shape or order."""
    question, separator, test = prompt.partition("\nYour code should pass this test:\n")
    if not separator or not (match := _PROMPT.fullmatch(question)):
        return False
    contract = match[1].lower()
    if contract not in (_NESTED_TUPLE, _COLUMN_TUPLES, _DECREASING):
        return False
    if (literal := _visible_literal_assertion(test, 2 if contract == _NESTED_TUPLE else 1)) is None:
        return False
    args, expected = literal
    if contract == _NESTED_TUPLE:
        left, right = args
        if type(left) is not tuple or not left or type(right) is not tuple or not right:
            return False
        flat = left + right
        return (type(expected) is tuple and all(type(item) is int for item in flat)
                and all(type(item) is int for item in expected) and expected == flat)
    if contract == _COLUMN_TUPLES:
        matrix = args[0]
        if (type(matrix) is not list or not matrix or type(expected) is not str
                or not all(type(row) is list and row and len(row) == len(matrix[0])
                           and all(type(cell) is tuple and cell for cell in row) for row in matrix)):
            return False
        try:
            display = ast.literal_eval(expected)
        except (SyntaxError, ValueError, TypeError, RecursionError):
            return False
        return type(display) is list and bool(display) and all(type(col) is tuple and col for col in display)
    seq = args[0]
    if type(seq) not in (list, tuple) or len(seq) < 2 or not all(type(item) is int for item in seq):
        return False
    # Both strict and non-strict decreasing semantics agree on strictly monotone inputs.
    return ((expected is True and all(left < right for left, right in itertools.pairwise(seq)))
            or (expected is False and all(left > right for left, right in itertools.pairwise(seq))))
