"""Selection-only filters for official SFT conversations."""

import ast
from ipaddress import IPv4Address
import re

from scripts.data_audit.mbpp_boundary import has_boundary_defect
from scripts.data_audit.mbpp_coordinates import has_coordinate_defect

_FENCE = re.compile(r"^```([^`\r\n]*)\r?\n(.*?)^```[ \t]*\r?$", re.MULTILINE | re.DOTALL)
_NON_PYTHON = frozenset("java c c++ cpp c# csharp js javascript ts typescript rust go golang ruby php swift kotlin scala prolog".split())
_PYTHON = frozenset({"py", "python", "python3"})
_IMPLEMENTATION = re.compile(r"\b(?:class|def|function|fn)\s+\w|^\s*#\s*include\b|\)\s*\{|:-", re.MULTILINE)
_PORT_VERB = r"\b(?:convert|translate|port|rewrite|migrate)\b"
_PORT_LANGUAGE = r"\b(?:java(?:script)?|c\+\+|c#|typescript|rust|golang|ruby|php|swift|kotlin|scala|prolog)(?!\w)"
_PORT_REQUEST = re.compile(rf"{_PORT_VERB}[^.\n]{{0,100}}{_PORT_LANGUAGE}|{_PORT_LANGUAGE}[^.\n]{{0,100}}{_PORT_VERB}", re.IGNORECASE)
_PYTHON_STATEMENTS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign,
                      ast.For, ast.While, ast.With, ast.Try, ast.If, ast.Match)


def _substantive_python(text):
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return False
    return any(isinstance(node, _PYTHON_STATEMENTS) or isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
               for node in tree.body)


def keep_magicoder_python(document, _record):
    """Keep an official Magicoder conversation unless it shows only a foreign-language implementation."""
    user, assistant = document["messages"]
    prompt, response = user["content"], assistant["content"]
    blocks = [(tag.strip().casefold(), body) for tag, body in _FENCE.findall(response)]
    if not any(tag in _NON_PYTHON and _IMPLEMENTATION.search(body) for tag, body in blocks):
        return True
    return (any((tag in _PYTHON and body.strip()) or (not tag and _substantive_python(body)) for tag, body in blocks)
            or _substantive_python(response) or bool(_PORT_REQUEST.search(prompt)))


_EULER_LAMINAE_ATTRIBUTION = re.compile(r"\binspired by project euler problem [1-9][0-9]{0,4}\b")
_LAMINAE_DEFINITION = re.compile(r"^def count_square_laminae\(", re.MULTILINE)
_PALINDROME_DEFINITION = re.compile(r"^def is_palindrome\(", re.MULTILINE)


def keep_magicoder_python_v2(document, record):
    """Also hold explicitly attributed benchmark-derived tasks in two complete contracts."""
    user, assistant = document["messages"]
    prompt = user["content"].casefold()
    definition = None
    if ("project euler" in prompt and _EULER_LAMINAE_ATTRIBUTION.search(prompt)
            and "square lamina" in prompt and "how many different square laminae can be formed" in prompt
            and "using up to a given number of tiles" in prompt):
        # This parameterized adaptation names its source but is not the original fixed-input prompt.
        definition = _LAMINAE_DEFINITION
    elif ("for a specific leetcode problem" in prompt
            and "determine if a given singly-linked list is a palindrome" in prompt
            and "returns a boolean indicating whether the linked list is a palindrome" in prompt):
        definition = _PALINDROME_DEFINITION
    if definition is not None and any(
        tag.strip().casefold() in _PYTHON and definition.search(body)
        for tag, body in _FENCE.findall(assistant["content"])
    ):
        return False
    return keep_magicoder_python(document, record)


_MBPP_IPV4_PROMPT = (
    "Write a function to check whether the given ip address is valid or not using regex."
    "\nYour code should pass this test:\n"
)
_IPV4_OCTET = r"(25[0-5]|2[0-4][0-9]|[0-1]?[0-9][0-9]?)"


def keep_mbpp_reference(document, _record):
    """Drop a proved IPv4 boundary failure; keep all unsupported references unchanged."""
    user, assistant = document["messages"]
    prompt, response = user["content"], assistant["content"]
    if not (prompt.startswith(_MBPP_IPV4_PROMPT) and response.startswith("```python\n")
            and response.endswith("\n```")):
        return True
    try:
        test = ast.parse(prompt[len(_MBPP_IPV4_PROMPT):]).body
        body = ast.parse(response[len("```python\n"):-len("\n```")]).body
    except (SyntaxError, ValueError, RecursionError):
        return True

    match test:
        case [ast.Assert(test=ast.Compare(
            left=ast.Call(func=ast.Name(id=entry), args=[ast.Constant(value=str(example))], keywords=[]),
            ops=[ast.Eq()], comparators=[ast.Constant(value="Valid IP address")],
        ))]:
            pass
        case _:
            return True
    match body:
        case [ast.Import(names=[ast.alias(name="re", asname=None)]),
              ast.Assign(targets=[ast.Name(id=pattern_name)], value=ast.Constant(value=str(pattern))),
              ast.FunctionDef(name=name, args=ast.arguments(posonlyargs=[], args=[ast.arg(arg=arg, annotation=None)],
                                                          vararg=None, kwonlyargs=[], kwarg=None, defaults=[]),
                              decorator_list=[], returns=None, body=[ast.If(
                                  test=ast.Call(func=ast.Attribute(value=ast.Name(id="re"), attr="search"),
                                                args=[ast.Name(id=regex_arg), ast.Name(id=input_arg)], keywords=[]),
                                  body=[ast.Return(value=ast.Constant(value="Valid IP address"))],
                                  orelse=[ast.Return(value=ast.Constant(value="Invalid IP address"))],
                              )])]:
            if (name, regex_arg, input_arg) != (entry, pattern_name, arg):
                return True
            if "re" in (name, pattern_name, arg) or pattern_name in (name, arg):
                return True
        case _:
            return True

    if not pattern.startswith("^") or not pattern.endswith("$"):
        return True
    octet_patterns = pattern[1:-1].split(r"\.")
    if len(octet_patterns) != 4 or octet_patterns[0] != _IPV4_OCTET:
        return True
    affected = None
    for i, octet in enumerate(octet_patterns[1:], 1):
        if not octet.startswith("(") or "(" + octet[1:].lstrip(" \t\r\n") != _IPV4_OCTET:
            return True
        if octet != _IPV4_OCTET and affected is None:
            affected = i
    if affected is None:
        return True

    try:
        octets = str(IPv4Address(example)).split(".")
        octets[affected] = "250"
        IPv4Address(".".join(octets))
    except ValueError:
        return True
    # For 250, only the first alternative matches, and it now requires literal whitespace.
    # The boundary address has no whitespace, so the known reference takes its invalid branch.
    return False


def keep_mbpp_reference_v2(document, record):
    """Exclude proved failures at integer boundaries."""
    if not keep_mbpp_reference(document, record):
        return False
    user, assistant = document["messages"]
    return not has_boundary_defect(user["content"], assistant["content"])


def keep_mbpp_reference_v3(document, record):
    """Exclude references that implement the reverse coordinate conversion."""
    if not keep_mbpp_reference_v2(document, record):
        return False
    user, assistant = document["messages"]
    return not has_coordinate_defect(user["content"], assistant["content"])


def keep_mbpp_reference_v4(document, record):
    """Exclude references that skip matching elements during list removal."""
    if not keep_mbpp_reference_v3(document, record):
        return False

    from scripts.data_audit.mbpp_list_filter import has_list_filter_defect

    user, assistant = document["messages"]
    return not has_list_filter_defect(user["content"], assistant["content"])


def keep_mbpp_reference_v5(document, record):
    """Exclude references that fail to count runs in singleton lists."""
    if not keep_mbpp_reference_v4(document, record):
        return False

    from scripts.data_audit.mbpp_list_filter import has_singleton_frequency_defect

    user, assistant = document["messages"]
    return not has_singleton_frequency_defect(user["content"], assistant["content"])


def keep_mbpp_reference_v6(document, record):
    """Exclude references with a static counterexample to the prompt."""
    if not keep_mbpp_reference_v5(document, record):
        return False

    from scripts.data_audit.mbpp_semantics import has_semantic_defect

    user, assistant = document["messages"]
    return not has_semantic_defect(user["content"], assistant["content"])


def keep_mbpp_reference_v7(document, record):
    """Exclude proved numeric-range and dictionary-sum errors."""
    if not keep_mbpp_reference_v6(document, record):
        return False

    from scripts.data_audit.mbpp_semantics import has_additional_semantic_defect

    user, assistant = document["messages"]
    return not has_additional_semantic_defect(user["content"], assistant["content"])


def keep_mbpp_reference_v8(document, record):
    """Exclude parity checks that constrain indices the prompt leaves unrestricted."""
    if not keep_mbpp_reference_v7(document, record):
        return False

    from scripts.data_audit.mbpp_semantics import has_index_parity_defect

    user, assistant = document["messages"]
    return not has_index_parity_defect(user["content"], assistant["content"])


def keep_mbpp_reference_v9(document, record):
    """Keep one original per matching prompt, assertion and reference family."""
    if not keep_mbpp_reference_v8(document, record):
        return False

    from nanochat.common import get_base_dir
    from scripts.data_audit.mbpp_families import duplicate_documents

    user, assistant = document["messages"]
    return (user["content"], assistant["content"]) not in duplicate_documents(get_base_dir())


def keep_mbpp_reference_v10(document, record):
    """Exclude references that accept a match before a trailing newline."""
    if not keep_mbpp_reference_v9(document, record):
        return False

    from scripts.data_audit.mbpp_semantics import has_complete_string_ending_defect

    user, assistant = document["messages"]
    return not has_complete_string_ending_defect(user["content"], assistant["content"])


def keep_mbpp_reference_v11(document, record):
    """Exclude tasks whose visible test contradicts the requested count."""
    if not keep_mbpp_reference_v10(document, record):
        return False

    from scripts.data_audit.mbpp_semantics import has_visible_count_contract_defect

    return not has_visible_count_contract_defect(document["messages"][0]["content"])


def keep_mbpp_reference_v12(document, record):
    """Exclude tasks whose visible test contradicts the requested shape or order."""
    if not keep_mbpp_reference_v11(document, record):
        return False

    from scripts.data_audit.mbpp_semantics import has_visible_structure_contract_defect

    return not has_visible_structure_contract_defect(document["messages"][0]["content"])
