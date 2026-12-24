"""Slack channels an answer may name: only ones that exist.

The Slack ingester keeps a directory of channels in Qdrant
(RagService.slack_channels reads it). The model is given the list
(`prompt_note`), and whatever it writes is checked afterwards
(`remove_unknown`): a channel that is not in the directory is replaced by
"the space's Slack", so a member is never sent to a channel that isn't there.
"""

import re
from collections.abc import Collection, Iterable

from chat_hacksman.models import ContextChunk

# What an unknown channel becomes.
GENERIC = "the space's Slack"

# A channel name as Slack allows it; it can't end in punctuation, so the
# full stop after "ask in #laser." is not part of it.
_NAME = r"#([A-Za-z0-9](?:[A-Za-z0-9._-]{0,78}[A-Za-z0-9])?)"
# A reference to a channel and the words that go with it: "the #laser
# channel on Slack", "**#laser**", "[#laser](https://...)". Not the "#"
# in a URL, an HTML entity or "##".
_REFERENCE = re.compile(
    r"(?P<the>\b[Tt]he\s+)?"
    rf"(?:\[{_NAME}\]\([^)\s]*\)|(?<![\w&/#])(?P<emphasis>[*_]{{0,2}}){_NAME}(?P=emphasis))"
    r"(?:\s+channel\b)?(?:\s+(?:on|in)\s+(?:the\s+)?Slack\b)?"
)
# Code is left alone: "#" starts a comment or a colour there.
_CODE = re.compile(r"```.*?(?:```|\Z)|`[^`\n]*`", re.DOTALL)
_HEX_COLOUR = re.compile(r"(?:[0-9a-fA-F]{3,4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})\Z")
# A screw size or a range ("#8-32", "#4-40x1"), not a channel.
_SIZE = re.compile(r"\d+(?:[-.x]\d+)*\Z")
_REPEATED = re.compile(
    rf"({re.escape(GENERIC)})(?:(?:,|,?\s+and|,?\s+or)\s+{re.escape(GENERIC)})+", re.IGNORECASE
)


def normalize(name: str) -> str:
    """A channel name as it is compared: no "#", lower case."""
    return name.strip().lstrip("#").lower()


def channels_in_sources(context: Iterable[ContextChunk]) -> set[str]:
    """The channels the sources themselves came from (their channel_name)."""
    names: set[str] = set()
    for chunk in context:
        value = chunk.metadata.get("channel_name")
        if isinstance(value, str) and normalize(value):
            names.add(normalize(value))
    return names


def storage_labels(context: Iterable[ContextChunk]) -> set[str]:
    """Words like "#B7-x" in the names of the storage locations of parts
    (their storage_locations), so they aren't taken for channels. Nothing
    else a part says counts: its notes may name a channel that is gone."""
    return {
        normalize(match.group(2) or match.group(4))
        for chunk in context
        for name in chunk.metadata.get("storage_locations") or ()
        for match in _REFERENCE.finditer(str(name))
    }


def prompt_note(channels: Collection[str] | None) -> str:
    """The system prompt's list of channels; "" if the directory is unknown."""
    if not channels:
        return ""
    listed = ", ".join(f"#{name}" for name in sorted(channels))
    return f"Slack channels that exist (name no others): {listed}."


def _could_be_channel(name: str) -> bool:
    """Not "#1" (a number), "#8-32" (a size) or "#ff8800" (a colour)."""
    return not _SIZE.match(name) and not _HEX_COLOUR.match(name)


def remove_unknown(answer: str, known: Collection[str] | None) -> tuple[str, list[str]]:
    """The answer with every Slack channel that is not in `known` replaced
    by GENERIC, and the names replaced, in order, once each. `known` holds
    normalized names; None (the directory could not be read) checks nothing."""
    if known is None:
        return answer, []
    unknown: list[str] = []

    def replace(match: re.Match[str]) -> str:
        name = match.group(2) or match.group(4)
        if normalize(name) in known or not _could_be_channel(name):
            return match.group(0)
        if normalize(name) not in unknown:
            unknown.append(normalize(name))
        the = match.group("the")
        return GENERIC if not the or the[0] == "t" else GENERIC[0].upper() + GENERIC[1:]

    parts: list[str] = []
    position = 0
    for code in _CODE.finditer(answer):
        parts.append(_REFERENCE.sub(replace, answer[position : code.start()]))
        parts.append(code.group(0))
        position = code.end()
    parts.append(_REFERENCE.sub(replace, answer[position:]))
    if not unknown:
        return answer, []
    return _REPEATED.sub(r"\1", "".join(parts)), unknown
