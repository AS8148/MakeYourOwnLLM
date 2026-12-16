"""Rules that hold out republished problems from FineMath and broken files from CodeParrot.

`reviewed_pretrain.py` applies these checks inside the filters named in
`configs/data/final_pt_stageC.json`; they read only the document text and cost 0 FLOPs.

- `keep_finemath_no_republished_problem` (FineMath) holds out pages that republish contest,
  benchmark or judge problems together with their answers: AMC/AIME/USAMO archives, GSM8K or MBPP
  sample pages, Aizu and LeetCode solution pages. It is a precaution, not a contamination check:
  it also holds out some ordinary practice pages and does not replace the course decontamination.
  The four `keep_finemath_*` functions form a chain: each applies the previous one and adds rules.
- `keep_codeparrot_without_html_or_conflict` (CodeParrot) holds out files with NUL bytes, whole
  HTML pages and files with an unresolved git merge conflict.
- The public `EULER_*` patterns and the `euler_*` helpers detect files that copy a Project Euler
  problem; `reviewed_pretrain._reproduces_euler_task` combines them.
"""

import ast
import re
import tokenize
from io import StringIO

# -----------------------------------------------------------------------------
# FineMath patterns: contest archives, benchmark samples and judge solutions

# Competition names that appear in archive headings ("2019 AMC 10A Problems").
_CONTEST_FAMILY = r"AMC[ \t]*(?:8|10|12)[AB]?|AIME(?:[ \t]+I{1,2})?|USAMO|USAJMO|IMO|WAEC"
# Public benchmark names that appear in "GSM8K sample questions" headings.
_BENCHMARK_FAMILY = (
    r"GSM8K|GSM[- ]Symbolic|MAWPS|ASDiv|SVAMP|MBPP(?:\+)?|HumanEval(?:Plus|\+)?|Calc-X"
)
_CONTEST_YEAR = r"(?:19|20)\d\d"
_CONTEST_SEASON = r"(?:spring|summer|fall|autumn|winter)"
_CONTEST_DATE = rf"{_CONTEST_YEAR}(?:[ \t]+{_CONTEST_SEASON})?"
# A heading that names a contest and "problems", "answers" or "exam": the page is an archive.
_CONTEST_HEADING = re.compile(
    rf"^\s*(?:#{{1,6}}\s*)?(?:{_CONTEST_YEAR}(?:[ \t]+{_CONTEST_SEASON}[ \t]+|\s+))?"
    rf"(?:{_CONTEST_FAMILY})"
    r"(?=[\s/:-])[^\n]{0,120}\b(?:problems?\b|questions?\b|answers?\b|exam\b)",
    re.IGNORECASE | re.MULTILINE,
)
# A heading that names a benchmark and "examples", "questions" or "dataset" (also in Chinese).
_BENCHMARK_HEADING = re.compile(
    rf"^\s*(?:#{{1,6}}[ \t]*)?(?:\d{{1,2}}[.)][ \t]*)?(?:{_BENCHMARK_FAMILY})(?!\w)"
    r"[ \t]*(?:[-:—、][ \t]*)?(?:examples?|sample[ \t]+questions?|problems?|questions?"
    r"|dataset|问题|例题|题目)"
    r"(?=\s|[:：]|$)",
    re.IGNORECASE | re.MULTILINE,
)
# "Question:" and "Answer:" labels: after a benchmark heading they mark a copied problem.
_QUESTION = re.compile(
    r"^\s*(?:[•*-][ \t]*)?(?:question|prompt|problem|task)[ \t]*[:：]", re.IGNORECASE | re.MULTILINE
)
_ANSWER = re.compile(
    r"^\s*(?:[•*-][ \t]*)?(?:answer|solution|reference[ \t]+solution)[ \t]*[:：]",
    re.IGNORECASE | re.MULTILINE,
)
# A link to an Aizu Online Judge problem, followed by a solution heading and code.
_AIZU_PROBLEM = re.compile(
    r"https?://(?:judge\.u-aizu\.ac\.jp/onlinejudge/description\.jsp\?id=|"
    r"onlinejudge\.u-aizu\.ac\.jp/problems/)([a-z0-9]+(?:_[a-z0-9]+)*)",
    re.IGNORECASE,
)
_AIZU_SOLUTION = re.compile(
    r"^\s*(?:#{1,6}[ \t]*)?(?:解答|解法|solution|accepted[ \t]+code)[ \t]*[:：]?[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)
# The start of an implementation: a code fence, a C-like or Python definition, an #include.
_IMPLEMENTATION = re.compile(
    r"(?:```(?:c\+\+|cpp|c|python|java)?\s*\n\s*(?!```)\S"
    r"|\b(?:int|void|double|bool|char)\s+\w+\s*\("
    r'|\b(?:def|class)[ \t]+\w+[ \t]*[(:{]|#include\s*[<"])',
    re.IGNORECASE | re.MULTILINE,
)
# LeetCode pages copied with an explicit attribution line and a solution in another language.
_LEETCODE_STATEMENT = re.compile(
    r"^#{1,6}[ \t]+problem statement[ \t]*\r?$", re.IGNORECASE | re.MULTILINE
)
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
# Mirrors of leetcode.ca: an attribution link, the problem title, its statement and its data
# (Input/Output examples or Constraints).
_LEETCODE_MIRROR = re.compile(
    r"^[ \t]*Formatted question description:[ \t]+"
    r"https?://(?:www\.)?leetcode\.ca/all/([1-9][0-9]*)\.html[ \t]*\r?$",
    re.IGNORECASE | re.MULTILINE,
)
_LEETCODE_PAGE = re.compile(r"^[ \t]*#{1,6}[ \t]+([1-9][0-9]*)\.[ \t]+\S[^\r\n]*", re.MULTILINE)
_LEETCODE_PREAMBLE = re.compile(
    r"\s*(?:(?:#{1,6}[ \t]+\S[^\r\n]*|(?:easy|medium|hard)[ \t]*)\r?\n\s*){0,3}",
    re.IGNORECASE,
)
_LEETCODE_SECTION_END = re.compile(
    r"^[ \t]*#{1,6}[ \t]+(?![ \t]|examples?\b|constraints\b)", re.IGNORECASE | re.MULTILINE
)
_LEETCODE_PROSE = re.compile(r"^[ \t]*[^\W\d_][^\r\n]*[.?][ \t]*\r?$", re.MULTILINE)
_LEETCODE_INPUT_OUTPUT = (
    r"(?:```[ \t]*)?Input[ \t]*:[ \t]*\S[^\r\n]*\r?\n"
    r"(?:[^\r\n]*\r?\n){0,4}[ \t]*Output[ \t]*:[ \t]*\S"
)
_LEETCODE_PROBLEM_DATA = re.compile(
    rf"^[ \t]*(?:{_LEETCODE_INPUT_OUTPUT}"
    r"|(?:#{1,6}[ \t]+)?Constraints[ \t]*:?[ \t]*\r?\n(?:[ \t]*\r?\n)*[^\r\n]*\w)",
    re.IGNORECASE | re.MULTILINE,
)
# Pages saved from leetcode.ca without the link: they open with the site notice and end with its
# footer.
_LEETCODE_CA_NOTICE = re.compile(
    r"\A[ \t\r\n]*All contents and pictures on this website come from the Internet and are updated "
    r"regularly every week\. They are for personal study and research only, and should not be used "
    r"for commercial purposes\. Thank you for your cooperation\.[ \t]*\r?\n(?:[ \t]*\r?\n)*"
)
_LEETCODE_CA_FOOTER = re.compile(r"^[ \t]*leetcode\.ca[ \t\r\n]*\Z", re.MULTILINE)
_LEETCODE_CA_EXAMPLE = re.compile(
    r"^[ \t]*Example[ \t]+[1-9][0-9]*:[ \t]*\r?\n"
    rf"(?:[ \t]*\r?\n)*(?:[ \t]*```[ \t]*\r?\n)?[ \t]*{_LEETCODE_INPUT_OUTPUT}",
    re.IGNORECASE | re.MULTILINE,
)
_LEETCODE_CA_CONSTRAINTS = re.compile(
    r"^[ \t]*Constraints:[ \t]*\r?\n(?:[ \t]*\r?\n)*[ \t]*[•*-][ \t]+\S",
    re.IGNORECASE | re.MULTILINE,
)
# LeetCode problem 1213 is copied in FineMath without any attribution, so the rules above cannot
# see it; these constants hold out only that problem (opening sentence, statement and its two
# examples). Public copy: https://leetcode.doocs.org/en/lc/1213/
_LEETCODE_1213_OPENING = "Given three integer arrays"
_LEETCODE_1213_STATEMENT = (
    _LEETCODE_1213_OPENING + " arr1, arr2 and arr3 sorted in strictly increasing order, "
    "return a sorted array of only the integers that appeared in all three arrays."
)
_LEETCODE_1213_EXAMPLES = (
    "Example 1: Input: arr1 = [1,2,3,4,5], arr2 = [1,2,5,7,9], arr3 = [1,3,4,5,8] Output: [1,5]",
    (
        "Example 2: Input: arr1 = [197,418,523,876,1356], arr2 = [501,880,1593,1710,1870], "
        "arr3 = [521,682,1337,1395,1764] Output: []"
    ),
)
# Markdown characters removed before comparing a page with the statement.
_LEETCODE_MARKUP = str.maketrans("", "", "#*`")
# Spaces around commas in number lists differ between copies ("1, 2" and "1,2").
_LEETCODE_LIST_SPACING = re.compile(r"(?<=\d) *, *(?=\d)")
# A copied problem starts near the top of the page.
_LEETCODE_OPENING_LIMIT = 2048
# Wiki revision pages of contest archives ('Difference between revisions of "2020 USAMO
# Problems"').
_CONTEST_REVISION = re.compile(
    rf"""^[ \t]*(?:#{{1,6}}[ \t]*)?Difference between revisions of ["“]{_CONTEST_DATE}[ \t]+"""
    rf"""(?:{_CONTEST_FAMILY.removesuffix("|WAEC")})(?=[ -/])[^\n"”]{{0,100}}\b"""
    r"""(?:problems?|solutions?|answer key)\b[^\n"”]{0,45}["”][ \t]*\r?$""",
    re.IGNORECASE | re.MULTILINE,
)
# -----------------------------------------------------------------------------
# CodeParrot patterns: HTML pages, merge conflicts and Project Euler copies

# A file that is one whole HTML page is a saved web page, not Python.
_HTML_ENVELOPE = re.compile(
    r"^\s*(?:<!doctype[ \t]+html\b|<html\b)[\s\S]*</html\s*>\s*$", re.IGNORECASE
)
# A git conflict marker at the start of a line ("<<<<<<< HEAD", "=======", ">>>>>>> branch").
_CONFLICT_MARKER = re.compile(
    r"^(?P<marker><{7}|={7}|>{7})(?:[ \t]+[^\r\n]*)?\r?$",
    re.MULTILINE,
)
# A link to one Project Euler problem.
EULER_TASK_URL = re.compile(
    r"(?<![\w/])https?://(?:www\.)?projecteuler\.net/problem=[1-9][0-9]{0,4}(?![\w/&?=])",
    re.IGNORECASE,
)
# The last paragraph of a docstring that asks the problem's question.
_EULER_QUESTION = re.compile(r"\b(?:which|what|how many)\b[^?]{1,500}\?$", re.IGNORECASE)
_PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n")
# Headings that attribute a file to a Project Euler problem.
EULER_TASK_HEADING = re.compile(
    r"^(?:project[ _-]+euler[ \t]+problem[ \t]+(?:no\.[ \t]*)?#?[0-9]{1,5}\b"
    r"|problem[ \t]+#?[0-9]{1,5}[ \t]+from[ \t]+project[ _-]+euler\b"
    r"|solution[ \t]+to[ \t]+project[ _-]+euler[ \t]+problem\b)",
    re.IGNORECASE,
)
# "Problem 24:" at the start of the line that holds the statement.
EULER_NUMBERED_TASK = re.compile(r"^problem[ \t]+#?[0-9]{1,5}[ \t]*:[ \t]*", re.IGNORECASE)
# "This script solves Project Euler problem ...".
EULER_SOLVES = re.compile(
    r"^(?:this (?:script|program|file)[ \t]+)?solves?[ \t]+(?:the[ \t]+)?"
    r"project[ _-]+euler[ \t]+problem\b",
    re.IGNORECASE,
)
# A request: a question ("What is ...?") or an instruction ("Find ..."), maybe after a condition.
_EULER_ASK = re.compile(
    # Do not consume a rejected candidate's punctuation and hide a later request.
    r"(?=(?:^|[.!?:]\s+)\s*("
    r"(?:(?:considering|given|if|when|for)\b[^\r\n!?]{1,240},[ \t]*(?:\r?\n[ \t]*)?)?"
    r"(?:what|which|how many)\b[^\n!?]{1,400}\?"
    r"|(?:find|determine|calculate|compute|give)\b[^\n!?]{1,400}[?!.]?))",
    re.IGNORECASE | re.MULTILINE,
)
# A word, to measure whether a request is long enough to be a real task.
_WORD = re.compile(r"\b\w+\b")
# Module variables in which some solution files store the problem link and statement.
_EULER_FIELDS = {"__problem_url__", "__problem_url___", "__problem_description__"}
# A problem statement is copied at the top of the file: only these first characters are read.
EULER_HEADER_LIMIT = 2048
EULER_STATEMENT_LIMIT = 8192
# Project Euler problem 3 is copied in CodeParrot without attribution, so the general rules cannot
# see it; these two constants hold out only that problem (its input number and its question).
EULER_PROBLEM_3_INPUT = "600851475143"
EULER_PROBLEM_3_QUESTION = re.compile(
    r"\bwhat[ \t]+is[ \t]+the[ \t]+largest[ \t]+prime[ \t]+factor[ \t]+of[ \t]+the[ \t]+number[ \t]"
    r"+" + EULER_PROBLEM_3_INPUT + r"[ \t]*\?",
    re.IGNORECASE,
)


# -----------------------------------------------------------------------------
# FineMath rules


def keep_finemath_no_contest_or_benchmark_copy(document: str, record: dict) -> bool:
    """Hold out contest archives and benchmark pages that list questions with their answers.

    A contest heading must be in the title area; a benchmark heading must be followed by a
    "Question:" label and then an "Answer:" label, so a page that only names GSM8K is kept.
    """
    # Titles sit at the top of a page; the windows keep a passing mention further down harmless.
    if _CONTEST_HEADING.search(document[:700]):
        return False
    heading = _BENCHMARK_HEADING.search(document[:1500])
    if heading is None:
        return True
    section = document[heading.end() : heading.end() + 3000]
    question = _QUESTION.search(section)
    return question is None or _ANSWER.search(section, question.end()) is None


def keep_finemath_no_judge_solution(document: str, record: dict) -> bool:
    """Apply the previous rule and also hold out Aizu judge problems posted with a solution."""
    if not keep_finemath_no_contest_or_benchmark_copy(document, record):
        return False
    # Both recognized URLs require this literal delimiter, regardless of case.
    if "://" not in document:
        return True
    problem = _AIZU_PROBLEM.search(document)
    if problem is None:
        return True
    # The solution heading must follow the link closely, and the code must follow the heading.
    solution = _AIZU_SOLUTION.search(document, problem.end(), problem.end() + 1300)
    return (
        solution is None
        or _IMPLEMENTATION.search(document, solution.end(), solution.end() + 2400) is None
    )


def _has_leetcode_statement_prose(document, start, end):
    """Return whether the range has a sentence of at least five words (a problem statement)."""
    return any(
        len(_WORD.findall(line[0])) >= 5 for line in _LEETCODE_PROSE.finditer(document, start, end)
    )


def _attributed_leetcode_mirror(document):
    """Return whether a page copies a leetcode.ca problem under its attribution link."""
    if document.find("://", 0, _LEETCODE_OPENING_LIMIT) == -1:
        return False
    source = _LEETCODE_MIRROR.search(document, 0, _LEETCODE_OPENING_LIMIT)
    if source is None or document[source.end() : source.end() + 1] not in ("", "\n"):
        return False
    end = source.end() + _LEETCODE_OPENING_LIMIT
    start = _LEETCODE_PREAMBLE.match(document, source.end(), end).end()
    # A title in the attributed block takes precedence over an earlier heading.
    title = _LEETCODE_PAGE.search(document, source.end(), start)
    if title is None:
        preceding = document[: source.start()].rstrip().rpartition("\n")[2]
        title = _LEETCODE_PAGE.fullmatch(preceding)
    # The problem number of the title must be the one of the link.
    if title is not None and title[1] != source[1]:
        return False
    boundary = _LEETCODE_SECTION_END.search(document, start, end)
    data = _LEETCODE_PROBLEM_DATA.search(document, start, boundary.start() if boundary else end)
    return data is not None and _has_leetcode_statement_prose(document, start, data.start())


def _leetcode_ca_problem_page(document):
    """Return whether a page is a leetcode.ca problem saved without its link.

    The page opens with the site notice, has a numbered title, a statement, an example and
    constraints, and ends with the site footer.
    """
    notice = _LEETCODE_CA_NOTICE.match(document)
    if notice is None:
        return False
    title = _LEETCODE_PAGE.match(document, notice.end())
    if title is None:
        return False
    footer = _LEETCODE_CA_FOOTER.search(document, title.end())
    if footer is None:
        return False
    boundary = _LEETCODE_SECTION_END.search(document, title.end(), footer.start())
    end = boundary.start() if boundary else footer.start()
    constraints = _LEETCODE_CA_CONSTRAINTS.search(document, title.end(), end)
    if constraints is None:
        return False
    example = _LEETCODE_CA_EXAMPLE.search(document, title.end(), constraints.start())
    return example is not None and _has_leetcode_statement_prose(
        document, title.end(), example.start()
    )


def _leetcode_1213_reproduction(document):
    """Return whether a page copies the statement and both examples of LeetCode problem 1213."""
    start = document.find(_LEETCODE_1213_OPENING, 0, _LEETCODE_OPENING_LIMIT)
    if start == -1:
        return False
    end = start + _LEETCODE_OPENING_LIMIT
    boundary = _LEETCODE_SECTION_END.search(document, start, end)
    section = " ".join(
        document[start : boundary.start() if boundary else end].translate(_LEETCODE_MARKUP).split()
    )
    if not section.startswith(_LEETCODE_1213_STATEMENT):
        return False
    section = _LEETCODE_LIST_SPACING.sub(",", section)
    first, second = _LEETCODE_1213_EXAMPLES
    offset = section.find(first, len(_LEETCODE_1213_STATEMENT))
    return offset != -1 and section.find(second, offset + len(first)) != -1


def keep_finemath_no_leetcode_copy(document: str, record: dict) -> bool:
    """Apply the previous rules and also hold out attributed LeetCode statements with solutions."""
    if not keep_finemath_no_judge_solution(document, record):
        return False
    if _attributed_leetcode_mirror(document):
        return False
    if "leetcode.com/problems/" not in document:
        return True
    # "Problem statement", then the attribution line, then a solution heading, then the code.
    for statement in _LEETCODE_STATEMENT.finditer(document):
        attribution = _LEETCODE_ATTRIBUTION.search(
            document, statement.end(), statement.end() + 1000
        )
        if attribution is None:
            continue
        for solution in _LEETCODE_SOLUTION.finditer(
            document, attribution.end(), attribution.end() + 4000
        ):
            if _LEETCODE_IMPLEMENTATION.search(document, solution.end(), solution.end() + 250):
                return False
    return True


def keep_finemath_no_republished_problem(document: str, record: dict) -> bool:
    """Apply all FineMath rules: also hold out contest wiki revisions and unattributed LeetCode.

    This is the check `reviewed_pretrain.keep_finemath_eligible` calls.
    """
    return (
        keep_finemath_no_leetcode_copy(document, record)
        and _CONTEST_REVISION.search(document[:700]) is None
        and not _leetcode_ca_problem_page(document)
        and not _leetcode_1213_reproduction(document)
    )


# -----------------------------------------------------------------------------
# CodeParrot rules


def keep_codeparrot_without_nul(document: str, record: dict) -> bool:
    """Hold out files with a NUL byte: Python source cannot contain one, so they are binary."""
    return "\x00" not in document


def _unresolved_conflict(document):
    """Return whether a file has a real, unresolved git merge conflict.

    The three markers must appear in order at the start of lines, and the Python tokenizer must
    read each of them as an operator at column 0. A conflict quoted inside a string literal (a
    test fixture, a docstring example) is therefore not a conflict.
    """
    markers = ("<<<<<<<", "=======", ">>>>>>>")
    # Cheap test first: most files do not contain the three markers in order at all.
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

    # Second pass: confirm the markers with the tokenizer, in order.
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


def keep_codeparrot_without_html_or_conflict(document: str, record: dict) -> bool:
    """Hold out files with a NUL byte, whole HTML pages and unresolved merge conflicts."""
    if not keep_codeparrot_without_nul(document, record):
        return False
    if document.lstrip().startswith("<") and _HTML_ENVELOPE.fullmatch(document):
        return False
    return not _unresolved_conflict(document)


# -----------------------------------------------------------------------------
# Project Euler helpers


def _is_main_guard(node):
    """Return whether a statement is `if __name__ == "__main__":`."""
    return (
        isinstance(node, ast.If)
        and isinstance(node.test, ast.Compare)
        and isinstance(node.test.left, ast.Name)
        and node.test.left.id == "__name__"
        and len(node.test.ops) == 1
        and isinstance(node.test.ops[0], ast.Eq)
        and isinstance(node.test.comparators[0], ast.Constant)
        and node.test.comparators[0].value == "__main__"
    )


def _obvious_bindings(tree, functions):
    """Return the names bound anywhere in the file other than by the top-level `functions`.

    A name in this set may not refer to the function of the same name when it is called, so a
    call through it proves nothing. `exec`, `eval` or a star import make every name uncertain.
    """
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
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"exec", "eval"}
        ):
            return functions.keys()
    return functions.keys() if "*" in blocked else blocked


def _printed_call(node):
    """Return `f` for a statement `print(f(...))` or `print(f"...{f(...)}...")`, else None."""
    if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
        return None
    call = node.value
    if not (
        isinstance(call.func, ast.Name)
        and call.func.id == "print"
        and len(call.args) == 1
        and not call.keywords
    ):
        return None
    arg = call.args[0]
    if isinstance(arg, ast.JoinedStr):
        fields = [field.value for field in arg.values if isinstance(field, ast.FormattedValue)]
        if len(fields) != 1:
            return None
        arg = fields[0]
    return arg.func.id if isinstance(arg, ast.Call) and isinstance(arg.func, ast.Name) else None


def _returns_calculation(function):
    """Return whether a function returns a computed value (not only constants) in its own body."""
    pending = list(function.body)
    while pending:
        node = pending.pop()
        if (
            isinstance(node, ast.Return)
            and node.value is not None
            and not isinstance(node.value, ast.Constant)
        ):
            return True
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            pending.extend(ast.iter_child_nodes(node))
    return False


def linked_euler_bundle(document):
    """Return whether a file bundles a linked Euler problem statement with a solver that prints it.

    The docstring must hold one problem link, a statement and a closing question; the main guard
    must print the result of a top-level function that computes it.
    """
    if (
        document.find("://", 0, EULER_HEADER_LIMIT) == -1
        or EULER_TASK_URL.search(document, 0, EULER_HEADER_LIMIT) is None
    ):
        return False
    try:
        tree = ast.parse(document)
    except (SyntaxError, ValueError, RecursionError):
        return False
    doc = (ast.get_docstring(tree, clean=False) or "").strip()
    links = list(EULER_TASK_URL.finditer("\n".join(doc.split("\n", 5)[:5])))
    if len(links) != 1 or EULER_TASK_URL.search(doc, links[0].end()) is not None:
        return False
    paragraphs = _PARAGRAPH_BREAK.split(doc[links[0].end() :].strip())
    if (
        len(paragraphs) < 2
        or not any("." in paragraph for paragraph in paragraphs[:-1])
        or not _EULER_QUESTION.search(paragraphs[-1])
    ):
        return False
    functions = {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and not node.decorator_list
    }
    blocked = _obvious_bindings(tree, {**functions, "print": None})
    if "print" in blocked:
        return False
    for guard in tree.body:
        if not _is_main_guard(guard):
            continue
        for statement in guard.body:
            name = _printed_call(statement)
            function = functions.get(name)
            if (
                function is not None
                and name not in blocked
                and function.lineno < guard.lineno
                and _returns_calculation(function)
            ):
                return True
    return False


def opening_string(document):
    """Return the leading string literal of a file, or "" if the file does not start with one.

    Only the tokenizer is used, so files in Python 2 syntax (which `ast.parse` rejects) still
    give their docstring.
    """
    tokens = tokenize.generate_tokens(StringIO(document[:EULER_STATEMENT_LIMIT]).readline)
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


def euler_has_request(text, *, after_statement=False):
    """Return whether a text contains a request long enough to be a problem task.

    A request counts with at least 8 words and a number, or 7 words after 12 words of statement:
    "Which is largest?" alone names no task. With `after_statement` the request must follow a
    finished sentence of at least six words.
    """
    for match in _EULER_ASK.finditer(text):
        ask = match[1]
        if after_statement:
            preceding = text[: match.start(1)].rstrip()
            if not preceding.endswith(".") or len(_WORD.findall(preceding)) < 6:
                continue
        words = len(_WORD.findall(ask))
        if (words >= 8 and any(char.isdecimal() for char in ask)) or (
            words >= 7 and len(_WORD.findall(text[: match.start()])) >= 12
        ):
            return True
    return False


def euler_description_task(document):
    """Return whether module variables (`__problem_url__`, `__problem_description__`) copy a task.

    Each variable must be assigned once, to a string literal, and never rebound or imported.
    """
    try:
        tree = ast.parse(document)
    except (SyntaxError, ValueError, RecursionError):
        return False
    fields, definitions = {}, set()
    for statement in tree.body:
        if not isinstance(statement, (ast.Assign, ast.AnnAssign)):
            continue
        targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
        names = {
            node.id for target in targets for node in ast.walk(target) if isinstance(node, ast.Name)
        }
        if not names & _EULER_FIELDS:
            continue
        if len(targets) != 1 or not isinstance(targets[0], ast.Name):
            return False
        name = targets[0].id
        if (
            name in fields
            or not isinstance(statement.value, ast.Constant)
            or not isinstance(statement.value.value, str)
        ):
            return False
        fields[name] = statement.value.value
        definitions.add(targets[0])
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Name)
            and node.id in _EULER_FIELDS
            and isinstance(node.ctx, (ast.Store, ast.Del))
            and node not in definitions
        ):
            return False
        if (
            isinstance(node, ast.alias)
            and (node.asname or node.name.partition(".")[0]) in _EULER_FIELDS
        ):
            return False
    urls = [fields[name] for name in ("__problem_url__", "__problem_url___") if name in fields]
    return (
        len(urls) == 1
        and EULER_TASK_URL.fullmatch(urls[0]) is not None
        and euler_has_request(fields.get("__problem_description__", "")[:EULER_STATEMENT_LIMIT])
    )
