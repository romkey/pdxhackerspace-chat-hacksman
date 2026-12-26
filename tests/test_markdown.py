"""The browser's markdown renderer (static/markdown.js), run under Node.

Skipped where Node isn't installed; GitHub's runners have it.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from chat_hacksman.citations import citations
from tests.conftest import MakeClient

NODE = shutil.which("node")
HARNESS = Path(__file__).parent / "markdown_harness.js"

needs_node = pytest.mark.skipif(NODE is None, reason="needs node")


def render(markdown: str, *args: str) -> str:
    assert NODE is not None
    result = subprocess.run(  # noqa: S603 - fixed command, input on stdin
        [NODE, str(HARNESS), *args], input=markdown, capture_output=True, text=True, check=True
    )
    return result.stdout


@needs_node
def test_paragraphs_and_emphasis() -> None:
    html = render("Use the **laser** with *care* and ~~not~~ `code`.\nSame paragraph.\n\nNext")
    assert html == (
        "<p>Use the <strong>laser</strong> with <em>care</em> and <del>not</del> "
        "<code>code</code>. Same paragraph.</p><p>Next</p>"
    )


@needs_node
def test_emphasis_does_not_end_inside_code() -> None:
    assert render("**a `b**` c** *d*[1]") == (
        "<p><strong>a <code>b**</code> c</strong> <em>d</em>"
        '<sup class="cite">[<a href="#source-1">1</a>]</sup></p>'
    )


@needs_node
def test_raw_html_is_text() -> None:
    html = render('<script>alert(1)</script> <img src=x onerror="alert(1)">')
    assert "<script" not in html
    assert "<img" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html


@needs_node
def test_links_allow_only_http() -> None:
    html = render(
        "[wiki](https://wiki.example.org/A_(b)) [bad](javascript:alert(1)) https://x.org/y."
    )
    new_tab = 'target="_blank" rel="noopener noreferrer"'
    assert f'<a href="https://wiki.example.org/A_(b)" {new_tab}>wiki</a>' in html
    assert "javascript" not in html
    assert ">bad<" not in html
    assert " bad " in html
    assert f'<a href="https://x.org/y" {new_tab}>https://x.org/y</a>.' in html


@needs_node
def test_citations_link_to_known_sources() -> None:
    html = render("Needs training [1]. See also [2, 3].")
    assert '<sup class="cite">[<a href="#source-1">1</a>]</sup>' in html
    assert '<sup class="cite">[<a href="#source-2">2</a>, 3]</sup>' in html


@needs_node
def test_citations_can_be_shown_with_another_number() -> None:
    html = render("Needs training [1]. See also [2, 3]; `pins[1]`.", "renumber")
    assert '<sup class="cite">[<a href="#source-2">2</a>]</sup>' in html
    assert '<sup class="cite">[3, 4]</sup>' in html
    assert "<code>pins[1]</code>" in html


@needs_node
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("A [3] and [1, 2].\n\n- **b [4]**\n- c [3]", [3, 1, 2, 4]),
        ("| a [2] | b |\n|---|---|\n| [5] | `x[1]` |", [2, 5]),
        ("A [2](https://x.org/a[7]) and [wiki](https://x.org/b[8])[3].", [2, 3]),
        ("See https://x.org/a[7] and <https://x.org/b[8]>[4].", [7, 4]),
        ("A stray ` here [2]\nand ` there [3].\n\n``x ` y[9]`` [1].", [2, 3, 1]),
        ("\\[9] \\` [1] ` [2]", [1, 2]),
        ("```python title=x[8]\ny[9]\n```\n[2]", [2]),
        ("```x[9]``` [2]", [2]),
        ("~~~\n[9]\n```\n[8]\n~~~\n[2]", [2]),
        ("1. Run:\n   ```sh\n   a[9]\n   ```\n   then [2]", [2]),
        ("> ```\n> a[9]\n> ```\n> then [2]", [2]),
        ("```\na[9]", []),
        ("> ```\n> a[9]\n\nafter [2]", [2]),
        ("- ```\n  a[9]\n\nafter [2]", [2]),
        ("    ```\n    a [3]\n    ```\n[2]", [3, 2]),
        ("**https://x.org/a**[2] (https://x.org/b)[3] ~https://x.org/c[4]", [2, 3, 4]),
        ("*a `b* [9]` [2] https://x.org/a** `c** [9]`", [2]),
        ("| a ` [2] | b ` [3] |\n|---|---|\n| c | [4] |", [2, 3, 4]),
    ],
)
def test_the_page_and_the_server_find_the_same_citations(text: str, expected: list[int]) -> None:
    assert list(dict.fromkeys(json.loads(render(text, "numbers")))) == expected
    assert citations(text, 99) == expected


@needs_node
def test_headings_lists_and_nesting() -> None:
    html = render("## Steps\n\n1. Book\n2. Attend\n   - glasses\n   - shoes\n3. Done\n\n- a\n- b")
    assert html == (
        '<h4 class="md-heading">Steps</h4>'
        "<ol><li>Book</li><li>Attend<ul><li>glasses</li><li>shoes</li></ul></li><li>Done</li></ol>"
        "<ul><li>a</li><li>b</li></ul>"
    )


@needs_node
def test_ordered_list_start_and_loose_items() -> None:
    html = render("3. three\n\n4. four")
    assert html == '<ol start="3"><li><p>three</p></li><li><p>four</p></li></ol>'


@needs_node
def test_fenced_code_is_literal() -> None:
    html = render('```bash\necho "<hi>" *not em* [1]\n```')
    assert html == '<pre class="md-code"><code>echo "&lt;hi&gt;" *not em* [1]</code></pre>'


@needs_node
def test_table_quote_and_rule() -> None:
    html = render("> **Note**\n\n| Tool | OK |\n|---|:-:|\n| Drill \\| press | yes |\n\n---")
    assert html == (
        "<blockquote><p><strong>Note</strong></p></blockquote>"
        '<div class="md-table"><table><thead><tr><th>Tool</th><th align="center">OK</th></tr>'
        '</thead><tbody><tr><td>Drill | press</td><td align="center">yes</td></tr></tbody>'
        "</table></div><hr>"
    )


@needs_node
def test_snake_case_is_not_emphasis() -> None:
    assert render("set snake_case_name now") == "<p>set snake_case_name now</p>"


def test_ui_loads_the_renderer_before_the_app(make_client: MakeClient) -> None:
    with make_client() as client:
        page = client.get("/").text
        assert client.get("/static/markdown.js").status_code == 200
    assert page.index("/static/markdown.js") < page.index("/static/app.js")
