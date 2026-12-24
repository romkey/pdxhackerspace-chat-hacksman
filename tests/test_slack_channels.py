import pytest

from chat_hacksman.models import ContextChunk
from chat_hacksman.slack_channels import (
    channels_in_sources,
    normalize,
    prompt_note,
    remove_unknown,
)

KNOWN = frozenset({"laser", "general", "3d-printing"})


def test_known_channels_are_left_alone() -> None:
    answer = "Ask in #laser, the #General channel or **#3d-printing**."
    assert remove_unknown(answer, KNOWN) == (answer, [])


@pytest.mark.parametrize(
    ("answer", "fixed"),
    [
        ("Ask in #laser-help.", "Ask in the space's Slack."),
        ("Ask in the #laser-help channel on Slack.", "Ask in the space's Slack."),
        ("The #cnc_router channel is the place.", "The space's Slack is the place."),
        ("Try **#cnc** or _#mill_.", "Try the space's Slack."),
        ("Try #cnc, #mill and #lathe; or #laser.", "Try the space's Slack; or #laser."),
        ("See [#cnc](https://x.slack.com/archives/C1) first.", "See the space's Slack first."),
        ("#cnc is where to ask", "the space's Slack is where to ask"),
    ],
)
def test_unknown_channels_become_the_spaces_slack(answer: str, fixed: str) -> None:
    assert remove_unknown(answer, KNOWN)[0] == fixed


def test_unknown_channels_are_reported_once_each_in_order() -> None:
    _, unknown = remove_unknown("Ask in #Mill, then #cnc, then #mill again.", KNOWN)
    assert unknown == ["mill", "cnc"]


def test_things_that_are_not_channels_are_left_alone() -> None:
    answer = (
        "# Heading\n"
        "## Another\n"
        "See https://wiki.example/Laser#safety and issue #12; the sign is #ff8800.\n"
        "Set `#cnc` in the config:\n"
        "```yaml\n"
        "#mill: comment\n"
        "color: #lathe\n"
        "```\n"
        "A&#39;s entity and C#sharp."
    )
    assert remove_unknown(answer, KNOWN) == (answer, [])


def test_an_unclosed_code_block_is_code_to_the_end() -> None:
    answer = "Ask in #cnc.\n```\n#mill"
    assert remove_unknown(answer, KNOWN) == ("Ask in the space's Slack.\n```\n#mill", ["cnc"])


def test_without_a_directory_nothing_is_checked() -> None:
    assert remove_unknown("Ask in #made-up.", None) == ("Ask in #made-up.", [])


def test_prompt_note_lists_the_channels_in_order() -> None:
    assert prompt_note({"laser", "general"}) == (
        "Slack channels that exist (name no others): #general, #laser."
    )
    assert prompt_note(None) == ""
    assert prompt_note(frozenset()) == ""


def test_channels_in_sources() -> None:
    chunks = [
        ContextChunk(collection="c", score=1, text="a", metadata={"channel_name": "#Old-Laser"}),
        ContextChunk(collection="c", score=1, text="b", metadata={"channel_name": 7}),
        ContextChunk(collection="c", score=1, text="c", metadata={"channel_name": " "}),
        ContextChunk(collection="c", score=1, text="d", metadata={}),
    ]
    assert channels_in_sources(chunks) == {"old-laser"}
    assert normalize(" #Laser ") == "laser"


def test_screw_sizes_are_not_channels() -> None:
    answer = "Use #8-32 or #4-40x1 screws, or ask in #3d-things."
    fixed, unknown = remove_unknown(answer, {"laser"})
    assert fixed == "Use #8-32 or #4-40x1 screws, or ask in the space's Slack."
    assert unknown == ["3d-things"]
