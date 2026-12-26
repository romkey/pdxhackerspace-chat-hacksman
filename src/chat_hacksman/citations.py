"""The sources an answer cites, [2] or [2, 5]: which, and numbering them 1, 2, 3...

static/markdown.js draws the citations, so they are found here by the same
rules: `_code_lines` follows its blocks (fences, quotes, lists, tables) and
`_INLINE` what it reads within a line. Keep the two in step;
tests/test_markdown.py compares them.
"""

import re
from collections.abc import Callable

from chat_hacksman.models import ContextChunk

_NUMBERS = r"\d{1,3}(?:\s*,\s*\d{1,3})*"
# A citation, or a link with one as its label, [2](https://...); and what has
# to be passed over whole, because brackets in it are not citations: escapes,
# inline code, other links and <https://...>.
_INLINE = re.compile(
    r"\\[\\`*_{}\[\]()#+\-.!|~>]"
    r"|(?P<ticks>`+).*?[^`](?P=ticks)(?!`)"
    r"|\[(?P<label>[^\]]+)\]"
    r"(?P<target>\(\s*<?(?:[^\s()<>]|\([^\s()<>]*\))+>?(?:\s+\"[^\"]*\")?\s*\))"
    rf"|\[(?P<numbers>{_NUMBERS})\]"
    r"|<https?://[^\s>]+>"
)

_FENCE = re.compile(r" {0,3}(`{3,}(?=[^`]*$)|~{3,})")
_HEADING = re.compile(r" {0,3}#{1,6}\s")
_RULE = re.compile(r" {0,3}([-*_])(\s*\1){2,}\s*$")
_QUOTE = re.compile(r" {0,3}>\s?(.*)$")
_LIST_ITEM = re.compile(r"(\s*)([-*+]|\d{1,9}[.)])\s+(.*)$")
_TABLE_SEPARATOR = re.compile(r"\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$")
_CELL_EDGE = re.compile(r"((?<!\\)\|)")

# A line's number in the answer, and its text inside the blocks it is in.
type _Line = tuple[int, str]


def _indent(text: str) -> int:
    spaces = text[: len(text) - len(text.lstrip())]
    return len(spaces.replace("\t", "    "))


def _starts_table(lines: list[_Line], i: int) -> bool:
    return (
        "|" in lines[i][1]
        and i + 1 < len(lines)
        and _TABLE_SEPARATOR.match(lines[i + 1][1]) is not None
    )


def _starts_block(lines: list[_Line], i: int) -> bool:
    text = lines[i][1]
    return _starts_table(lines, i) or any(
        pattern.match(text) for pattern in (_FENCE, _HEADING, _RULE, _QUOTE, _LIST_ITEM)
    )


def _list_item(lines: list[_Line], i: int, item: re.Match[str]) -> tuple[list[_Line], int]:
    """The lines inside the list item that starts at lines[i], and where the
    next thing starts."""
    indent = _indent(item[1] + "x")
    content_indent = indent + len(item[2]) + 1
    body = [(lines[i][0], item[3])]
    i += 1
    blank = False
    while i < len(lines):
        number, text = lines[i]
        if not text.strip():
            blank = True
            body.append((number, ""))
            i += 1
            continue
        leading = _indent(text)
        nested = _LIST_ITEM.match(text) is not None
        if leading > indent and (leading >= content_indent - 1 or nested):
            spaces = len(text) - len(text.lstrip())
            body.append((number, text[min(spaces, content_indent) :]))
            blank = False
        elif not blank and not nested and not _starts_block(lines, i):
            body.append((number, text.strip()))
        else:
            break
        i += 1
    return body, i


def _code_lines(lines: list[_Line], code: set[int], tables: set[int]) -> None:
    """Adds the numbers of the lines in code blocks, and in tables."""
    i = 0
    while i < len(lines):
        number, text = lines[i]
        if fence := _FENCE.match(text):
            code.add(number)
            i += 1
            while i < len(lines):
                number, text = lines[i]
                code.add(number)
                i += 1
                if text.strip().startswith(fence[1]):
                    break
        elif _HEADING.match(text) or _RULE.match(text):
            i += 1
        elif _QUOTE.match(text):
            inner: list[_Line] = []
            while i < len(lines) and (quote := _QUOTE.match(lines[i][1])):
                inner.append((lines[i][0], quote[1]))
                i += 1
            _code_lines(inner, code, tables)
        elif _starts_table(lines, i):
            tables.add(number)
            i += 2
            while i < len(lines) and "|" in lines[i][1]:
                tables.add(lines[i][0])
                i += 1
        elif item := _LIST_ITEM.match(text):
            body, i = _list_item(lines, i, item)
            _code_lines(body, code, tables)
        else:
            i += 1


def _map_citations(answer: str, new_number: Callable[[int], int]) -> str:
    """The answer with new_number applied to each number it cites, in order."""

    def replace(match: re.Match[str]) -> str:
        numbers = match["numbers"] or match["label"]
        if not numbers or not re.fullmatch(_NUMBERS, numbers):
            return match[0]
        changed = re.sub(r"\d+", lambda n: str(new_number(int(n[0]))), numbers)
        return f"[{changed}]{match['target'] or ''}"

    lines = re.sub(r"\r\n?", "\n", answer).split("\n")
    code: set[int] = set()
    tables: set[int] = set()
    _code_lines(list(enumerate(lines)), code, tables)
    for number, text in enumerate(lines):
        if number not in code:
            # Nothing in a table reaches from one cell into the next.
            parts = _CELL_EDGE.split(text) if number in tables else [text]
            lines[number] = "".join(_INLINE.sub(replace, part) for part in parts)
    return "\n".join(lines)


def citations(answer: str, source_count: int) -> list[int]:
    """The source numbers the answer cites that exist, in order, once each."""
    found: dict[int, None] = {}

    def note(number: int) -> int:
        if 1 <= number <= source_count:
            found[number] = None
        return number

    _map_citations(answer, note)
    return list(found)


def renumber_citations(
    answer: str, context: list[ContextChunk]
) -> tuple[str, list[ContextChunk], list[int]]:
    """The answer with its citations numbered 1, 2, 3... in the order they
    first appear, the sources reordered to match (the cited ones, then the
    rest), and the numbers now cited. A number with no source stays as it is."""
    cited = citations(answer, len(context))
    new_numbers = {old: new for new, old in enumerate(cited, start=1)}
    sources = [context[n - 1] for n in cited]
    sources += [chunk for n, chunk in enumerate(context, start=1) if n not in new_numbers]
    renumbered = _map_citations(answer, lambda n: new_numbers.get(n, n))
    return renumbered, sources, list(new_numbers.values())
