"""Hold discarded-input and missing-fixture MBPP defects without executing code."""

import ast
import re

from scripts.data_audit.sft_filters import keep_mbpp_reference_v12

_SPLIT = re.compile(r"write a function to split the given string at uppercase letters by using regex\.", re.IGNORECASE)
_TREE = re.compile(r"write a function to calculate the height of the given binary tree\.", re.IGNORECASE)


def _ast(text):
    try:
        return ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return None


def _reference_loses_prefix(code, assertion):
    if not isinstance(assertion.test, ast.Compare) or not isinstance(assertion.test.left, ast.Call):
        return False
    if not isinstance(assertion.test.left.func, ast.Name) or len(code.body) != 2:
        return False
    imp, fun = code.body
    if not isinstance(imp, ast.Import) or [(n.name, n.asname) for n in imp.names] != [('re', None)]:
        return False
    if (not isinstance(fun, ast.FunctionDef) or fun.name != assertion.test.left.func.id or fun.decorator_list
            or len(fun.args.args) != 1 or len(fun.body) != 1 or not isinstance(fun.body[0], ast.Return)):
        return False
    call = fun.body[0].value
    return (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name) and call.func.value.id == 're' and call.func.attr == 'findall'
            and not call.keywords and len(call.args) == 2 and isinstance(call.args[0], ast.Constant)
            and call.args[0].value == '[A-Z][^A-Z]*' and isinstance(call.args[1], ast.Name)
            and call.args[1].id == fun.args.args[0].arg)


def _passive_function(node):
    """A definition that evaluates neither decorators, defaults nor annotations."""
    if not isinstance(node, ast.FunctionDef) or node.decorator_list or node.returns:
        return False
    args = node.args
    return not (args.defaults or args.kwonlyargs or args.vararg or args.kwarg
                or any(a.annotation for a in (*args.posonlyargs, *args.args)))


def _missing_fixture(code, assertion):
    if not isinstance(assertion.test, ast.Compare) or not isinstance(call := assertion.test.left, ast.Call):
        return False
    args = call.args
    if (len(args) != 1 or not isinstance(args[0], ast.Name) or args[0].id != 'root'
            or call.keywords or not isinstance(call.func, ast.Name)):
        return False
    # Rule out module/class-body statements that could bind the fixture dynamically.
    # Initializer and height bodies are not called while the bare root is resolved.
    if len(code.body) != 2:
        return False
    cls, func = code.body
    return (isinstance(cls, ast.ClassDef) and cls.name != 'root'
            and not (cls.decorator_list or cls.bases or cls.keywords)
            and len(cls.body) == 1 and _passive_function(cls.body[0])
            and cls.body[0].name == '__init__'
            and _passive_function(func) and func.name == call.func.id and func.name != 'root')


def keep_mbpp_reference_v13(document, record):
    """Extend V12 with a discarded input prefix and an absent visible fixture."""
    if not keep_mbpp_reference_v12(document, record):
        return False
    user, assistant = document['messages']
    prompt, marker, test = user['content'].partition('\nYour code should pass this test:\n')
    if not marker or not (_SPLIT.fullmatch(prompt) or _TREE.fullmatch(prompt)):
        return True
    tree = _ast(test)
    if tree is None or len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
        return True
    assertion = tree.body[0]
    body = re.fullmatch(r'```python\n(.*)\n```', assistant['content'], re.DOTALL)
    code = _ast(body[1]) if body else None
    if code is None:
        return True
    if _SPLIT.fullmatch(prompt):
        return not _reference_loses_prefix(code, assertion)
    return not _missing_fixture(code, assertion)
