"""The sidebar beside the chat: where the bot's answers come from, questions
to try, and the reminder that it can be wrong.

Admins edit its text in the settings panel's rich text editor; the HTML is
cleaned here, to an allowlist of tags and attributes, before it is saved,
and the page puts it in with innerHTML.
"""

import html

import nh3

# What the editor makes, and nothing that runs or loads anything.
ALLOWED_TAGS = {
    "p",
    # A browser's contenteditable can still make <div> lines (pasting, or
    # Enter in one it made); dropping them would join the lines.
    "div",
    "br",
    "h3",
    "h4",
    "strong",
    "b",
    "em",
    "i",
    "u",
    "s",
    "ul",
    "ol",
    "li",
    "a",
    "blockquote",
    "code",
    "hr",
}
ALLOWED_ATTRIBUTES = {"a": {"href", "title"}}
URL_SCHEMES = {"http", "https", "mailto"}

MAX_HTML_LENGTH = 20_000
MAX_QUESTIONS = 12
MAX_QUESTION_LENGTH = 200

DEFAULT_QUESTIONS = (
    "How do I get trained on the laser cutter?",
    "How do I check the space is locked up when I leave?",
    "What books does the library have on electronics?",
    "When is the next open house?",
    "Where are the soldering irons?",
)

_DEFAULT_HTML = """\
<h3>Where answers come from</h3>
<p>{bot_name} answers only from what the space has written down, and cites it:</p>
<ul>
<li>the wiki, policies and signs around the space</li>
<li>the library catalog: books, ebooks and audiobooks</li>
<li>members' discussions on the space's Slack</li>
<li>the events calendar</li>
{parts}</ul>
<p>If none of those cover your question, it says so and suggests who to ask.</p>
<h3>Please check</h3>
<p>{bot_name} is an AI and can make mistakes. Check the sources it cites, \
and for anything about safety, ask a person.</p>
<p><em>Then again, have you ever asked a human a question?</em></p>
"""


def default_html(bot_name: str, *, parts_inventory: bool = False) -> str:
    """The sidebar's text until an admin saves their own."""
    parts = "<li>Part-DB, the parts inventory: electronic components and where they are</li>\n"
    return _DEFAULT_HTML.format(
        bot_name=html.escape(bot_name), parts=parts if parts_inventory else ""
    )


def clean_html(value: str) -> str:
    """value with only the allowed tags and attributes, links that open
    safely, and comments dropped."""
    return nh3.clean(
        value,
        tags=ALLOWED_TAGS,
        attributes=ALLOWED_ATTRIBUTES,
        url_schemes=URL_SCHEMES,
        link_rel="noopener noreferrer",
        strip_comments=True,
    ).strip()


def clean_questions(questions: list[str]) -> list[str]:
    """The questions trimmed, blank and repeated ones dropped, in order."""
    seen: set[str] = set()
    result: list[str] = []
    for question in questions:
        text = " ".join(question.split())
        if text and text not in seen:
            seen.add(text)
            result.append(text)
    return result
