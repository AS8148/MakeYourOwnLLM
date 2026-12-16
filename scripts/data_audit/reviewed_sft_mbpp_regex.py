"""A backtracking matcher for a subset of Python regular expressions, run inside the interpreter.

Some MBPP reference solutions call `re`. To evaluate them without running them,
`reviewed_sft_mbpp_machine` sends `re.*` calls here: the pattern is parsed with the standard
library's own parser, then matched by `records`, which charges every step to the interpreter's
work budget. Patterns, flags or texts outside the subset give no verdict (Outside).
"""

import re
import warnings
from dataclasses import dataclass
from types import SimpleNamespace

# The standard library's own regex parser, so patterns are read exactly as `re` reads them
# (the module was renamed in Python 3.11).
try:
    from re import _constants as C
    from re import _parser as parser
except ImportError:
    import sre_constants as C
    import sre_parse as parser

from .reviewed_sft_machine import SIZE, Fault, Outside

# `re` functions and flags that may be used.
REGEX = ("compile", "findall", "finditer", "fullmatch", "match", "search", "split", "sub", "subn")
REGEX_FLAGS = {
    x: int(getattr(re, x))
    for x in (
        "A",
        "ASCII",
        "I",
        "IGNORECASE",
        "M",
        "MULTILINE",
        "S",
        "DOTALL",
        "U",
        "UNICODE",
        "X",
        "VERBOSE",
    )
}
# Flags the matcher implements (LOCALE and DEBUG are not).
ALLOWED_FLAGS = sum(
    int(x) for x in (re.ASCII, re.IGNORECASE, re.MULTILINE, re.DOTALL, re.UNICODE, re.VERBOSE)
)
# Longest pattern, text or replacement accepted, in characters.
MAX_TEXT = 256


@dataclass(eq=False, frozen=True)
class Regex:
    """A compiled pattern: the parse tree and whether the pattern text is ASCII."""

    parsed: object
    ascii_pattern: bool


@dataclass(eq=False, frozen=True)
class Match:
    """A match: the text, the span of each group, and the group names."""

    text: str
    spans: tuple
    names: dict

    def group(self, key):
        """Text of a group, or None when it did not take part in the match."""
        begin, end = self.span(key)
        return None if begin == -1 else self.text[begin:end]

    def span(self, key):
        """Span of a group by number or name; (-1, -1) when it did not take part."""
        if type(key) is str:
            key = self.names.get(key, -1)
        if type(key) not in (int, bool) or not 0 <= key < len(self.spans):
            raise Fault("IndexError")
        return self.spans[key] or (-1, -1)


def nullable(nodes):
    """True when the parsed nodes can match the empty string."""
    for op, item in nodes:
        if op is C.AT or op in (C.MAX_REPEAT, C.MIN_REPEAT) and (item[0] == 0 or nullable(item[2])):
            continue
        if op is C.SUBPATTERN and nullable(item[3]):
            continue
        if op is C.BRANCH and any(nullable(arm) for arm in item[1]):
            continue
        return False
    return True


def validate(m, nodes, depth=0):
    """Check that every node of a parse tree is in the supported subset."""
    if depth >= 24:
        raise Outside("regex_parse_bound")
    for op, item in nodes:
        m.charge()
        if op is C.SUBPATTERN:
            validate(m, item[3], depth + 1)
        elif op is C.BRANCH:
            for arm in item[1]:
                validate(m, arm, depth + 1)
        elif op in (C.MIN_REPEAT, C.MAX_REPEAT):
            if nullable(item[2]):
                raise Outside("regex_nullable_repeat")
            validate(m, item[2], depth + 1)
        elif op is C.IN:
            if any(k not in (C.RANGE, C.LITERAL, C.NEGATE, C.CATEGORY) for k, _ in item):
                raise Outside("regex_character_class")
        elif op not in (C.ANY, C.AT, C.CATEGORY, C.LITERAL, C.NOT_LITERAL):
            raise Outside("regex_opcode")


def pattern(m, text, flags=0):
    """Parse and validate a pattern string (or pass a compiled Regex through)."""
    if isinstance(text, Regex) and flags == 0:
        return text
    if type(text) is not str or type(flags) not in (int, bool):
        raise Outside("regex_signature")
    if len(text) > MAX_TEXT or flags & ~ALLOWED_FLAGS:
        raise Outside("regex_parse_bound")
    m.charge(len(text))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = parser.parse(text, flags)
        validate(m, parsed)
    except (RecursionError, OverflowError):
        raise Outside("regex_parse_bound") from None
    except (re.error, ValueError):
        # An invalid pattern raised by the limited parser is not exclusion evidence.
        raise Outside("regex_parse_rejected") from None
    if parsed.state.flags & ~ALLOWED_FLAGS:
        raise Outside("regex_flags")
    return Regex(parsed, text.isascii())


def word(ch, flags):
    """True when a character is a word character under the flags."""
    return bool(ch) and (not flags & re.ASCII or ch.isascii()) and (ch.isalnum() or ch == "_")


def char_match(op, item, ch, flags):
    """True when one character matches a single-character node under the flags."""
    if op is C.ANY:
        return ch != "\n" or bool(flags & re.DOTALL)
    if op is C.CATEGORY:
        if item is C.CATEGORY_DIGIT or item is C.CATEGORY_NOT_DIGIT:
            value = ch.isdecimal() and (not flags & re.ASCII or ch.isascii())
            return value == (item is C.CATEGORY_DIGIT)
        if item is C.CATEGORY_SPACE or item is C.CATEGORY_NOT_SPACE:
            value = ch in " \t\r\n\f\v" if flags & re.ASCII else ch.isspace()
            return value == (item is C.CATEGORY_SPACE)
        if item is C.CATEGORY_WORD or item is C.CATEGORY_NOT_WORD:
            return word(ch, flags) == (item is C.CATEGORY_WORD)
        raise Outside("regex_category")
    if op is C.IN:
        negate = item[0][0] is C.NEGATE
        return negate != any(char_match(k, v, ch, flags) for k, v in (item[1:] if negate else item))
    if flags & re.IGNORECASE and (
        op is C.RANGE and item[1] > 127 or op in (C.LITERAL, C.NOT_LITERAL) and item > 127
    ):
        raise Outside("regex_unicode_casefold")
    equivalents = (ord(ch.lower()), ord(ch.upper())) if flags & re.IGNORECASE else (ord(ch),)
    if op is C.RANGE:
        return any(item[0] <= x <= item[1] for x in equivalents)
    return (item in equivalents) == (op is C.LITERAL)


def anchor(kind, text, pos, flags):
    """True when a start, end or word-boundary anchor holds at a position."""
    if kind == C.AT_BEGINNING_STRING:
        return pos == 0
    if kind == C.AT_BEGINNING:
        return pos == 0 or bool(flags & re.MULTILINE) and text[pos - 1] == "\n"
    if kind == C.AT_END_STRING:
        return pos == len(text)
    if kind == C.AT_END:
        return (
            pos == len(text)
            or text[pos] == "\n"
            and (bool(flags & re.MULTILINE) or pos == len(text) - 1)
        )
    if kind in (C.AT_BOUNDARY, C.AT_NON_BOUNDARY):
        a = word(text[pos - 1] if pos else "", flags)
        b = word(text[pos] if pos < len(text) else "", flags)
        return bool(text) and (a != b) == (kind == C.AT_BOUNDARY)
    raise Outside("regex_anchor")


def records(m, regex, text, mode):
    """Yield matches of the pattern in the text in Python's order for the given mode."""
    if type(text) is not str or len(text) > MAX_TEXT:
        raise Outside("regex_text_bound")
    parsed = regex.parsed
    maxpos = len(text)
    captures = (None,) * parsed.state.groups

    def seq(nodes, i, p, caps, flags):
        """Yield (end, captures) for each way `nodes[i:]` can match from position `p`."""
        m.charge()
        if i == len(nodes):
            yield p, caps
            return
        op, item = nodes[i]
        if op is C.AT:
            tails = ((p, caps),) if anchor(item, text, p, flags) else ()
        elif op is C.SUBPATTERN:
            g, add, clear, inner = item
            inner_flags = (flags & ~clear) | add
            if add & (re.ASCII | re.UNICODE):
                inner_flags = (inner_flags & ~(re.ASCII | re.UNICODE)) | (
                    add & (re.ASCII | re.UNICODE)
                )
            tails = (
                (q, caps2 if g is None else (*caps2[:g], (p, q), *caps2[g + 1 :]))
                for q, caps2 in seq(inner, 0, p, caps, inner_flags)
            )
        elif op is C.BRANCH:
            tails = (z for arm in item[1] for z in seq(arm, 0, p, caps, flags))
        elif op in (C.MAX_REPEAT, C.MIN_REPEAT):
            lo, hi, inner = item
            greedy = op is C.MAX_REPEAT

            def repeat(q, caps2, count):
                """Yield the ends of `count` or more repetitions, greedy or lazy."""
                m.charge()
                if not greedy and count >= lo:
                    yield q, caps2
                if count < hi and q < maxpos:
                    for end, caps3 in seq(inner, 0, q, caps2, flags):
                        if end <= q:
                            raise Outside("regex_nullable_repeat")
                        yield from repeat(end, caps3, count + 1)
                if greedy and count >= lo:
                    yield q, caps2

            tails = repeat(p, caps, 0)
        elif p == maxpos:
            return
        else:
            if flags & re.IGNORECASE and not (regex.ascii_pattern and text.isascii()):
                raise Outside("regex_unicode_casefold")
            tails = ((p + 1, caps),) if char_match(op, item, text[p], flags) else ()
        for q, c in tails:
            yield from seq(nodes, i + 1, q, c, flags)

    skip_empty = False
    pos = 0
    single = mode in ("match", "fullmatch", "search")
    try:
        while pos <= maxpos:
            for end, groups in seq(parsed, 0, pos, captures, parsed.state.flags):
                if end == pos and skip_empty or mode == "fullmatch" and end != maxpos:
                    continue
                yield Match(text, ((pos, end), *groups[1:]), parsed.state.groupdict)
                if single:
                    return
                skip_empty = end == pos
                pos = end
                break
            else:
                if mode in ("match", "fullmatch"):
                    return
                pos += 1
                skip_empty = False
    except RecursionError:
        raise Outside("regex_work_bound") from None


def group_records(matches):
    """Yield what `findall` returns for each match: the whole match, one group or a tuple."""
    for hit in matches:
        n = len(hit.spans) - 1
        if n <= 1:
            yield hit.group(n) or ""
        else:
            yield tuple(hit.group(i) or "" for i in range(1, n + 1))


def bind(names, defaults, args, kw):
    """Bind positional and keyword arguments to the parameter names, or raise Outside."""
    if len(args) > len(names) or any(k not in names or k in names[: len(args)] for k in kw):
        raise Outside("regex_signature")
    passed = {**defaults, **dict(zip(names, args)), **kw}
    if not all(n in passed for n in names):
        raise Outside("regex_signature")
    return [passed[n] for n in names]


def regex_call(m, obj, name, args, kw):
    """Evaluate a call of a `re` function or of a method of a Regex or Match."""
    if isinstance(obj, Match):
        if name == "group" and not kw:
            return (
                obj.group(0)
                if not args
                else obj.group(args[0])
                if len(args) == 1
                else tuple(map(obj.group, args))
            )
        if name in ("start", "end", "span") and not kw and len(args) <= 1:
            span = obj.span(args[0] if args else 0)
            return span if name == "span" else span[name == "end"]
        if name == "groups" and len(args) <= 1 and not kw:
            return tuple(
                args[0] if x is None and args else x
                for x in (obj.group(i) for i in range(1, len(obj.spans)))
            )
        raise Outside("regex_match_member")
    if name == "compile" and obj is None:
        return pattern(m, *bind(("pattern", "flags"), {"flags": 0}, args, kw))
    if name not in REGEX or name == "compile":
        raise Outside("regex_member")
    fields = (
        ("repl", "string", "count")
        if name in ("sub", "subn")
        else ("string", "maxsplit")
        if name == "split"
        else ("string",)
    )
    names = fields if obj is not None else ("pattern", *fields, "flags")
    defaults = {k: 0 for k in names if k in ("flags", "count", "maxsplit")}
    values = bind(names, defaults, args, kw)
    if obj is None:
        obj = pattern(m, values.pop(0), values.pop())
    repl = values.pop(0) if name in ("sub", "subn") else None
    text, *limits = values
    matches = records(m, obj, text, name)
    if name in ("match", "search", "fullmatch"):
        return next(matches, None)
    if name == "finditer":
        return m.measured(matches)
    if name == "findall":
        return m.bound(list(group_records(matches)))
    n = limits[0]
    if type(n) not in (int, bool):
        raise Outside("regex_signature")
    if name in ("sub", "subn"):
        if type(repl) is not str or len(repl) > MAX_TEXT:
            raise Outside("regex_replacement")
        state = obj.parsed.state
        try:
            referenced, literals = parser.parse_template(
                repl, SimpleNamespace(groups=state.groups - 1, groupindex=state.groupdict)
            )
        except (re.error, IndexError, ValueError):
            raise Outside("regex_replacement") from None
    pos, pieces, hits = 0, [], 0
    if n >= 0:
        for hit in matches:
            a, b = hit.span(0)
            pieces.append(text[pos:a])
            if name == "split":
                pieces.extend(hit.group(i) for i in range(1, len(hit.spans)))
            else:
                if referenced:
                    fragments = literals.copy()
                    for index, group in referenced:
                        fragments[index] = hit.group(group) or ""
                    m.charge(len(fragments))
                    if sum(map(len, fragments)) > SIZE:
                        raise Outside("collection_bound")
                    pieces.append("".join(fragments))
                else:
                    pieces.extend(literals)
            pos, hits = b, hits + 1
            if len(pieces) >= SIZE:
                raise Outside("collection_bound")
            if n and hits >= n:
                break
    if type(text) is not str:
        raise Outside("regex_signature")
    pieces.append(text[pos:])
    if name == "split":
        return m.bound(pieces)
    if sum(map(len, pieces)) > SIZE:
        raise Outside("collection_bound")
    out = "".join(pieces)
    return (out, hits) if name == "subn" else out
