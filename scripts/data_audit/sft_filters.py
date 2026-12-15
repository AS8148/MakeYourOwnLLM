"""Selection-only filters for official SFT conversations."""

import ast
import re
from ipaddress import IPv4Address
from symtable import symtable

from scripts.data_audit.mbpp_boundary import has_boundary_defect
from scripts.data_audit.mbpp_coordinates import has_coordinate_defect

_FENCE = re.compile(r"^```([^`\r\n]*)\r?\n(.*?)^```[ \t]*\r?$", re.MULTILINE | re.DOTALL)
_NON_PYTHON = frozenset(["java", "c", "c++", "cpp", "c#", "csharp", "js", "javascript", "ts", "typescript", "rust", "go", "golang", "ruby", "php", "swift", "kotlin", "scala", "prolog"])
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


# Project Euler 173 asks for one fixed instance, not a function of an arbitrary tile limit.
_LAMINAE_COUNT = (
    r"(?:how many (?:different |distinct )?square laminae (?:can|could) be formed"
    r"|(?:count|(?:find|determine|return|calculate) the number of) "
    r"(?:different |distinct )?square laminae)"
)
_EULER_173_LIMIT = r"(?:using|with) (?:up to|at most|no more than) (?:one million|1(?:[, _]?000){2}) (?:square )?tiles"
_EULER_173_QUESTION = re.compile(
    rf"(?:^|[.!?:]\s+)(?:{_EULER_173_LIMIT},?\s+{_LAMINAE_COUNT}"
    rf"|{_LAMINAE_COUNT}[^.!?]*\b{_EULER_173_LIMIT})\b",
    re.MULTILINE,
)
_LAMINAE_TASK = re.compile(_LAMINAE_COUNT)
_EULER_173_SOURCE = re.compile(r"\bproject euler (?:problem )?#?173\b|\bprojecteuler\.net/problem=173\b")

# LeetCode 234: require the head-to-boolean task plus attribution or both canonical examples.
_LINKED_LIST_PALINDROME = re.compile(
    r"\b(?:if|whether) (?:an? |the )?(?:given )?(?:singly[- ])?linked list is (?:a palindrome|palindromic)\b"
    r"|\bhead of (?:an? |the )?singly[- ]linked list\b[^.!?]{0,100}"
    r"\breturn true if it is a palindrome or false otherwise\b"
)
_BOOLEAN_RESULT = re.compile(r"\breturns?\s+(?:a |either )?`?(?:bool(?:ean)?|true|false)\b")
_LEETCODE_234_SOURCE = re.compile(
    r"\bspecific leetcode problem\b|\bleetcode (?:problem )?#?234\b"
    r"|\bleetcode\.com/problems/palindrome-linked-list\b"
)
_LEETCODE_234_EXAMPLES = tuple(
    re.compile(rf"\[\s*{values}\s*\][^[]{{0,80}}?\b{result}\b")
    for values, result in ((r"1,\s*2,\s*2,\s*1", "true"), (r"1,\s*2", "false"))
)

# LeetCode 387 and 929: examples provide evidence only together with the output contract.
_FIRST_UNIQUE_INDEX = re.compile(
    r"\bindex of the first (?:unique|non[- ]repeating) character\b"
    r"|\bindex of (?:the )?first character that (?:appears|occurs) (?:only )?once\b"
)
_NO_UNIQUE_INDEX = re.compile(r"\breturn\s+`?-1\b|\bor\s+`?-1 if\b")
_FIRST_UNIQUE_EXAMPLES = tuple(
    re.compile(
        rf"""["']{value}["'][^.?!]{{0,100}}?(?:\b(?:index|output(?: should be)?)\s*:?|[-=]>)\s*`?{result}\b"""
    )
    for value, result in (("leetcode", 0), ("loveleetcode", 2))
)
_UNIQUE_EMAIL_COUNT = re.compile(
    r"\b(?:number of|count(?: of)?) (?:unique|different|distinct)(?:,? formatted)? (?:e-?mail )?addresses\b"
)
_EMAIL_PLUS_RULE = re.compile(
    r"\b(?:ignore|discard|drop|remove)\b[^.\n]{0,60}\bafter\b[^.\n]{0,28}\+"
    r"|\bafter the (?:first )?plus sign\b[^.\n]{0,35}\b(?:ignored|discarded|dropped|removed)\b"
)
_EMAIL_DOT_RULE = re.compile(r"\b(?:remove|strip|ignore|without)\b[^.\n]{0,40}\b(?:dots|periods)\b")
_LEETCODE_929_EXAMPLE = re.compile(
    r"""\[\s*["']test\.email\+alex@leetcode\.com["']\s*,\s*"""
    r"""["']test\.e\.mail\+bob\.cathy@leetcode\.com["']\s*,\s*"""
    r"""["']testemail\+david@lee\.tcode\.com["']\s*\]"""
)


def _reproduces_magicoder_benchmark(prompt):
    if "square laminae" in prompt and _EULER_173_QUESTION.search(prompt):
        return True
    if (
        "linked list" in prompt and "palindrom" in prompt
        and _LINKED_LIST_PALINDROME.search(prompt) and _BOOLEAN_RESULT.search(prompt)
        and (_LEETCODE_234_SOURCE.search(prompt) or all(example.search(prompt) for example in _LEETCODE_234_EXAMPLES))
    ):
        return True
    if (
        "loveleetcode" in prompt and _FIRST_UNIQUE_INDEX.search(prompt) and _NO_UNIQUE_INDEX.search(prompt)
        and all(example.search(prompt) for example in _FIRST_UNIQUE_EXAMPLES)
    ):
        return True
    return (
        "testemail+david@lee.tcode.com" in prompt and _LEETCODE_929_EXAMPLE.search(prompt) is not None
        and _UNIQUE_EMAIL_COUNT.search(prompt) is not None
        and _EMAIL_PLUS_RULE.search(prompt) is not None and _EMAIL_DOT_RULE.search(prompt) is not None
    )


def _laminae_uses_unbound_sqrt(response):
    # The independently defective adaptation calls bare sqrt without binding it anywhere.
    if "sqrt" not in response:
        return False
    source = response
    if "```" in response:
        source = "\n".join(
            body for tag, body in _FENCE.findall(response) if not tag.strip() or tag.strip().casefold() in _PYTHON
        )
    try:
        module = symtable(source, "<Magicoder response>", "exec")
    except (SyntaxError, ValueError, RecursionError):
        return False
    if any(
        symbol.get_name() == "sqrt" and (symbol.is_assigned() or symbol.is_imported() or symbol.is_declared_global())
        for symbol in module.get_symbols()
    ):
        return False
    return any(
        symbol.get_name() == "sqrt" and symbol.is_global() and symbol.is_referenced()
        for child in module.get_children() for symbol in child.get_symbols()
    )


def keep_magicoder_python_v2(document, record):
    """Hold reproduced benchmark questions and independently defective laminae code."""
    user, assistant = document["messages"]
    prompt = user["content"].casefold()
    if _reproduces_magicoder_benchmark(prompt):
        return False
    if ("square laminae" in prompt
            and _EULER_173_SOURCE.search(prompt) and _LAMINAE_TASK.search(prompt)
            and _laminae_uses_unbound_sqrt(assistant["content"])):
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
