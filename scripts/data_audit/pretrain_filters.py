"""Text-only selection hooks for official pretraining builds."""

import ast
from io import StringIO
import re
import tokenize


_CONTEST_FAMILY = r"AMC[ \t]*(?:8|10|12)[AB]?|AIME(?:[ \t]+I{1,2})?|USAMO|USAJMO|IMO|WAEC"
_BENCHMARK_FAMILY = r"GSM8K|GSM[- ]Symbolic|MAWPS|ASDiv|SVAMP|MBPP(?:\+)?|HumanEval(?:Plus|\+)?|Calc-X"
_CONTEST_HEADING = re.compile(
    rf"^\s*(?:#{{1,6}}\s*)?(?:(?:19|20)\d\d\s+)?(?:{_CONTEST_FAMILY})"
    r"(?=[\s/:-])[^\n]{0,120}\b(?:problems?\b|questions?\b|answers?\b|exam\b)",
    re.IGNORECASE | re.MULTILINE,
)
_BENCHMARK_HEADING = re.compile(
    rf"^\s*(?:#{{1,6}}[ \t]*)?(?:\d{{1,2}}[.)][ \t]*)?(?:{_BENCHMARK_FAMILY})(?!\w)"
    r"[ \t]*(?:[-:—、][ \t]*)?(?:examples?|sample[ \t]+questions?|problems?|questions?|dataset|问题|例题|题目)"
    r"(?=\s|[:：]|$)",
    re.IGNORECASE | re.MULTILINE,
)
_QUESTION = re.compile(r"^\s*(?:[•*-][ \t]*)?(?:question|prompt|problem|task)[ \t]*[:：]", re.IGNORECASE | re.MULTILINE)
_ANSWER = re.compile(
    r"^\s*(?:[•*-][ \t]*)?(?:answer|solution|reference[ \t]+solution)[ \t]*[:：]",
    re.IGNORECASE | re.MULTILINE,
)
_AIZU_PROBLEM = re.compile(
    r"https?://(?:judge\.u-aizu\.ac\.jp/onlinejudge/description\.jsp\?id=|"
    r"onlinejudge\.u-aizu\.ac\.jp/problems/)([a-z0-9]+(?:_[a-z0-9]+)*)",
    re.IGNORECASE,
)
_AIZU_SOLUTION = re.compile(
    r"^\s*(?:#{1,6}[ \t]*)?(?:解答|解法|solution|accepted[ \t]+code)[ \t]*[:：]?[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)
_IMPLEMENTATION = re.compile(
    r'(?:```(?:c\+\+|cpp|c|python|java)?\s*\n\s*(?!```)\S'
    r'|\b(?:int|void|double|bool|char)\s+\w+\s*\('
    r'|\b(?:def|class)[ \t]+\w+[ \t]*[(:{]|#include\s*[<"])',
    re.IGNORECASE | re.MULTILINE,
)
_LEETCODE_STATEMENT = re.compile(r"^#{1,6}[ \t]+problem statement[ \t]*\r?$", re.IGNORECASE | re.MULTILINE)
_LEETCODE_ATTRIBUTION = re.compile(
    r"^Problem statement taken from:[ \t]+https?://(?:www\.)?leetcode\.com/problems/"
    r"[a-z0-9]+(?:-[a-z0-9]+)*/?\.?[ \t]*\r?$",
    re.IGNORECASE | re.MULTILINE,
)
_LEETCODE_SOLUTION = re.compile(
    r"^#{1,6}[ \t]+(?:C\+\+|Go(?:lang)?|JavaScript) solution[ \t]*\r?$",
    re.IGNORECASE | re.MULTILINE,
)
_LEETCODE_IMPLEMENTATION = re.compile(r"\bclass[ \t]+Solution[ \t]*\{")
_CONTEST_REVISION = re.compile(
    rf"""^[ \t]*(?:#{{1,6}}[ \t]*)?Difference between revisions of ["“](?:19|20)\d{{2}}[ \t]+"""
    rf"""(?:{_CONTEST_FAMILY.removesuffix("|WAEC")})(?=[ -/])[^\n"”]{{0,100}}\b"""
    r"""(?:problems?|solutions?|answer key)\b[^\n"”]{0,45}["”][ \t]*\r?$""",
    re.IGNORECASE | re.MULTILINE,
)
_HTML_ENVELOPE = re.compile(r"^\s*(?:<!doctype[ \t]+html\b|<html\b)[\s\S]*</html\s*>\s*$", re.IGNORECASE)
_CONFLICT_MARKER = re.compile(
    r"^(?P<marker><{7}|={7}|>{7})(?:[ \t]+[^\r\n]*)?\r?$",
    re.MULTILINE,
)
_EULER_TASK_URL = re.compile(
    r"(?<![\w/])https?://(?:www\.)?projecteuler\.net/problem=[1-9][0-9]{0,4}(?![\w/&?=])",
    re.IGNORECASE,
)
_EULER_QUESTION = re.compile(r"\b(?:which|what|how many)\b[^?]{1,500}\?$", re.IGNORECASE)
_PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n")
_EULER_TASK_HEADING = re.compile(
    r"^(?:project[ _-]+euler[ \t]+problem[ \t]+(?:no\.[ \t]*)?#?[0-9]{1,5}\b"
    r"|problem[ \t]+#?[0-9]{1,5}[ \t]+from[ \t]+project[ _-]+euler\b"
    r"|solution[ \t]+to[ \t]+project[ _-]+euler[ \t]+problem\b)",
    re.IGNORECASE,
)
_EULER_NUMBERED_TASK = re.compile(r"^problem[ \t]+#?[0-9]{1,5}[ \t]*:[ \t]*", re.IGNORECASE)
_EULER_ASK = re.compile(
    r"(?:^|[.!?]\s+)\s*((?:find|determine|calculate|compute|give|what|which|how many)\b[^\n!?]{1,400}[?!.]?)",
    re.IGNORECASE | re.MULTILINE,
)
_EULER_WORD = re.compile(r"\b\w+\b")
_EULER_FIELDS = {"__problem_url__", "__problem_url___", "__problem_description__"}
_EULER_HEADER_LIMIT = 2048
_EULER_STATEMENT_LIMIT = 8192
_EULER_003_INPUT = "600851475143"
_EULER_003_QUESTION = re.compile(
    r"\bwhat[ \t]+is[ \t]+the[ \t]+largest[ \t]+prime[ \t]+factor[ \t]+of[ \t]+the[ \t]+number[ \t]+"
    + _EULER_003_INPUT + r"[ \t]*\?",
    re.IGNORECASE,
)


def keep_finemath_provenance(document: str, record: dict) -> bool:
    """Hold scoped contest headings and benchmark Q&A republication cues.

    This precaution also holds some legitimate practice pages. It is not a
    contamination check and does not replace official decontamination.
    """
    if _CONTEST_HEADING.search(document[:700]):
        return False
    heading = _BENCHMARK_HEADING.search(document[:1500])
    if heading is None:
        return True
    section = document[heading.end():heading.end() + 3000]
    question = _QUESTION.search(section)
    return question is None or _ANSWER.search(section, question.end()) is None


def keep_finemath_provenance_v2(document: str, record: dict) -> bool:
    """Also hold explicit Aizu judge solutions, without claiming test leakage."""
    if not keep_finemath_provenance(document, record):
        return False
    # Both recognized URLs require this literal delimiter, regardless of case.
    if "://" not in document:
        return True
    problem = _AIZU_PROBLEM.search(document)
    if problem is None:
        return True
    solution = _AIZU_SOLUTION.search(document, problem.end(), problem.end() + 1300)
    return solution is None or _IMPLEMENTATION.search(
        document, solution.end(), solution.end() + 2400
    ) is None


def keep_finemath_provenance_v3(document: str, record: dict) -> bool:
    """Also hold explicitly attributed LeetCode statement-and-solution pages."""
    if not keep_finemath_provenance_v2(document, record):
        return False
    if "leetcode.com/problems/" not in document:
        return True
    for statement in _LEETCODE_STATEMENT.finditer(document):
        attribution = _LEETCODE_ATTRIBUTION.search(document, statement.end(), statement.end() + 1000)
        if attribution is None:
            continue
        for solution in _LEETCODE_SOLUTION.finditer(document, attribution.end(), attribution.end() + 4000):
            if _LEETCODE_IMPLEMENTATION.search(document, solution.end(), solution.end() + 250):
                return False
    return True


def keep_codeparrot_source(document: str, record: dict) -> bool:
    """Reject embedded NULs, which Python does not permit in source text."""
    return "\x00" not in document


def keep_finemath_provenance_v4(document: str, record: dict) -> bool:
    """Also hold explicit dated contest-archive revision pages."""
    return keep_finemath_provenance_v3(document, record) and _CONTEST_REVISION.search(document[:700]) is None


def _unresolved_conflict(document):
    markers = ("<<<<<<<", "=======", ">>>>>>>")
    offset = 0
    for marker in markers:
        offset = document.find(marker, offset)
        if offset < 0:
            return False
        offset += len(marker)

    pending = []
    previous, line, stage = 0, 1, 0
    for match in _CONFLICT_MARKER.finditer(document):
        marker = match["marker"]
        if marker == markers[1] and match[0].strip() != marker:
            continue  # Separator accepts whitespace, not a label.
        offset = match.start()
        line += document.count("\n", previous, offset)
        previous = offset
        pending.append((line, marker))
        # Check only for an ordered subsequence here: a quoted opener may
        # appear between two real marks, but must not reset the lexical state.
        if stage < len(markers) and marker == markers[stage]:
            stage += 1
    if stage != len(markers):
        return False

    remaining = iter(pending)
    target = next(remaining, None)
    stage = 0
    try:
        for token in tokenize.generate_tokens(StringIO(document).readline):
            row, column = token.start
            while target is not None and target[0] < row:
                target = next(remaining, None)
            if target is None:
                break
            if row != target[0] or column != 0:
                continue
            marker = target[1]
            # A multiline string has no operator here. A zero-width DEDENT
            # may occur at the right position before the actual operator.
            if token.type != tokenize.OP or token.string != marker[:2]:
                continue
            target = next(remaining, None)
            if marker == markers[0]:
                stage = 1
            elif marker == markers[1] and stage:
                stage = 2
            elif marker == markers[2] and stage == 2:
                return True
    except (SyntaxError, tokenize.TokenError):
        return False  # No verified triple before the tokenizer stopped.
    return False


def keep_codeparrot_source_v2(document: str, record: dict) -> bool:
    """Also hold full HTML pages and lexically confirmed unresolved conflicts."""
    if not keep_codeparrot_source(document, record):
        return False
    if document.lstrip().startswith("<") and _HTML_ENVELOPE.fullmatch(document):
        return False
    return not _unresolved_conflict(document)


def _is_main_guard(node):
    return (isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name) and node.test.left.id == "__name__"
            and len(node.test.ops) == 1 and isinstance(node.test.ops[0], ast.Eq)
            and isinstance(node.test.comparators[0], ast.Constant)
            and node.test.comparators[0].value == "__main__")


def _obvious_bindings(tree, functions):
    """Conservatively collect competing names, including in nested scopes."""
    blocked = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node is not functions.get(node.name):
                blocked.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            blocked.add(node.id)
        elif isinstance(node, ast.arg):
            blocked.add(node.arg)
        elif isinstance(node, ast.alias):
            blocked.add(node.asname or node.name.partition(".")[0])
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            blocked.update(node.names)
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
            if node.name:
                blocked.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            blocked.add(node.rest)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"exec", "eval"}:
            return functions.keys()
    return functions.keys() if "*" in blocked else blocked


def _printed_call(node):
    if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
        return None
    call = node.value
    if not (isinstance(call.func, ast.Name) and call.func.id == "print" and len(call.args) == 1 and not call.keywords):
        return None
    arg = call.args[0]
    if isinstance(arg, ast.JoinedStr):
        fields = [field.value for field in arg.values if isinstance(field, ast.FormattedValue)]
        if len(fields) != 1:
            return None
        arg = fields[0]
    return arg.func.id if isinstance(arg, ast.Call) and isinstance(arg.func, ast.Name) else None


def _returns_calculation(function):
    pending = list(function.body)
    while pending:
        node = pending.pop()
        if isinstance(node, ast.Return) and node.value is not None and not isinstance(node.value, ast.Constant):
            return True
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            pending.extend(ast.iter_child_nodes(node))
    return False


def _linked_euler_bundle(document):
    if (document.find("://", 0, _EULER_HEADER_LIMIT) == -1
            or _EULER_TASK_URL.search(document, 0, _EULER_HEADER_LIMIT) is None):
        return False
    try:
        tree = ast.parse(document)
    except (SyntaxError, ValueError, RecursionError):
        return False
    doc = (ast.get_docstring(tree, clean=False) or "").strip()
    links = list(_EULER_TASK_URL.finditer("\n".join(doc.split("\n", 5)[:5])))
    if len(links) != 1 or _EULER_TASK_URL.search(doc, links[0].end()) is not None:
        return False
    paragraphs = _PARAGRAPH_BREAK.split(doc[links[0].end():].strip())
    if (len(paragraphs) < 2 or not any("." in paragraph for paragraph in paragraphs[:-1])
            or not _EULER_QUESTION.search(paragraphs[-1])):
        return False
    functions = {node.name: node for node in tree.body
                 if isinstance(node, ast.FunctionDef) and not node.decorator_list}
    blocked = _obvious_bindings(tree, {**functions, "print": None})
    if "print" in blocked:
        return False
    for guard in tree.body:
        if not _is_main_guard(guard):
            continue
        for statement in guard.body:
            name = _printed_call(statement)
            function = functions.get(name)
            if function is not None and name not in blocked and function.lineno < guard.lineno:
                if _returns_calculation(function):
                    return True
    return False


def keep_codeparrot_source_v3(document: str, record: dict) -> bool:
    """Hold explicitly linked Euler question-and-solver mirrors, not general solutions."""
    return keep_codeparrot_source_v2(document, record) and not _linked_euler_bundle(document)


def _opening_string(document):
    """Read an unambiguous leading literal without parsing legacy Python bodies."""
    tokens = tokenize.generate_tokens(StringIO(document[:_EULER_STATEMENT_LIMIT]).readline)
    try:
        for token in tokens:
            if token.type in (tokenize.NL, tokenize.COMMENT):
                continue
            if token.type != tokenize.STRING or next(tokens).type != tokenize.NEWLINE:
                return ""
            value = ast.literal_eval(token.string)
            return value if isinstance(value, str) else ""
    except (SyntaxError, ValueError, tokenize.TokenError):
        return ""
    return ""


def _euler_has_request(text):
    for match in _EULER_ASK.finditer(text):
        ask = match[1]
        if ask.lower().startswith(("what", "which", "how ")) and not ask.endswith("?"):
            continue
        words = len(_EULER_WORD.findall(ask))
        if ((words >= 8 and any(char.isdecimal() for char in ask))
                or (words >= 7 and len(_EULER_WORD.findall(text[:match.start()])) >= 12)):
            return True
    return False


def _euler_docstring_task(document, linked):
    doc = _opening_string(document).strip()
    lines = doc.splitlines()
    head = "\n".join(lines[:5])
    if linked and (link := _EULER_TASK_URL.search(head)):
        if len(_EULER_TASK_URL.findall(doc)) == 1 and _euler_has_request(doc[link.end():]):
            return True
    for index, line in enumerate(lines[:5]):
        if not (heading := _EULER_TASK_HEADING.match(line.strip())):
            continue
        attribution = heading[0].lower()
        if attribution.startswith("solution") and not re.search(r"\d", attribution):
            for numbered in lines[index + 1:index + 8]:
                if match := _EULER_NUMBERED_TASK.match(numbered.strip()):
                    return _euler_has_request(numbered.strip()[match.end():])
        elif _euler_has_request("\n".join(lines[index + 1:])):
            return True
    return False


def _euler_description_task(document):
    try:
        tree = ast.parse(document)
    except (SyntaxError, ValueError, RecursionError):
        return False
    fields, definitions = {}, set()
    for statement in tree.body:
        if not isinstance(statement, (ast.Assign, ast.AnnAssign)):
            continue
        targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
        names = {node.id for target in targets for node in ast.walk(target) if isinstance(node, ast.Name)}
        if not names & _EULER_FIELDS:
            continue
        if len(targets) != 1 or not isinstance(targets[0], ast.Name):
            return False
        name = targets[0].id
        if name in fields or not isinstance(statement.value, ast.Constant) or not isinstance(statement.value.value, str):
            return False
        fields[name] = statement.value.value
        definitions.add(targets[0])
    for node in ast.walk(tree):
        if (isinstance(node, ast.Name) and node.id in _EULER_FIELDS
                and isinstance(node.ctx, (ast.Store, ast.Del)) and node not in definitions):
            return False
        if isinstance(node, ast.alias) and (node.asname or node.name.partition(".")[0]) in _EULER_FIELDS:
            return False
    urls = [fields[name] for name in ("__problem_url__", "__problem_url___") if name in fields]
    return (len(urls) == 1 and _EULER_TASK_URL.fullmatch(urls[0]) is not None
            and _euler_has_request(fields.get("__problem_description__", "")[:_EULER_STATEMENT_LIMIT]))


def keep_codeparrot_source_v4(document: str, record: dict) -> bool:
    """Also hold explicit reproductions of Euler tasks, whether or not a solver is supplied."""
    if not keep_codeparrot_source_v3(document, record):
        return False
    # This complete question is reproduced without attribution in the approved cache.
    if (document.find(_EULER_003_INPUT, 0, _EULER_STATEMENT_LIMIT) != -1
            and _EULER_003_QUESTION.search(document, 0, _EULER_STATEMENT_LIMIT) is not None):
        return False
    header = document[:_EULER_HEADER_LIMIT].lower()
    linked = "://" in header and _EULER_TASK_URL.search(header) is not None
    if not linked and not any(label in header for label in ("project euler", "project_euler", "project-euler")):
        return True
    return not (_euler_docstring_task(document, linked)
                or linked and "__problem_description__" in header and _euler_description_task(document))
