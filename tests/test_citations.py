"""Finding an answer's citations and numbering them in order."""

import pytest

from chat_hacksman.citations import citations, renumber_citations
from chat_hacksman.models import ContextChunk


def _chunk(text: str) -> ContextChunk:
    return ContextChunk(collection="hs_member", score=0.9, text=text, metadata={})


def test_citations_keep_existing_sources_once_in_order() -> None:
    assert citations("See [2], and [1][2]. Not [9] or [0].", 3) == [2, 1]
    assert citations("No sources here.", 3) == []
    assert citations("Both [3, 1].", 3) == [3, 1]


def test_citations_are_renumbered_in_order_with_their_sources() -> None:
    context = [_chunk(f"source {n}") for n in range(1, 12)]
    answer, sources, cited = renumber_citations("A [9], B [10][11], C [2, 9]. Not [99].", context)
    assert answer == "A [1], B [2][3], C [4, 1]. Not [99]."
    assert cited == [1, 2, 3, 4]
    assert [chunk.text for chunk in sources] == [
        f"source {n}" for n in (9, 10, 11, 2, 1, 3, 4, 5, 6, 7, 8)
    ]


def test_a_citation_written_as_a_link_keeps_its_url() -> None:
    context = [_chunk("one"), _chunk("two")]
    answer, _, cited = renumber_citations("See [2](https://x.org/a[1]) and [1].", context)
    assert (answer, cited) == ("See [1](https://x.org/a[1]) and [2].", [1, 2])


@pytest.mark.parametrize(
    "code",
    [
        "`pins[1]`",
        "``a ` b[1]``",
        "\n```c\nx = pins[1];\n```\n",
        "\n~~~\npins[1]\n~~~\n",
        "\\[1]",
        "\n```\npins[1]",
    ],
)
def test_code_is_not_renumbered(code: str) -> None:
    context = [_chunk("one"), _chunk("two"), _chunk("three")]
    answer, sources, cited = renumber_citations(f"See [3]: {code}", context)
    assert answer == f"See [1]: {code}"
    assert cited == [1]
    assert [chunk.text for chunk in sources] == ["three", "one", "two"]
