"""The sidebar beside the chat: defaults, admins' edits, and cleaning its HTML."""

from collections.abc import Callable

from chat_hacksman.sidebar import (
    DEFAULT_QUESTIONS,
    MAX_QUESTIONS,
    clean_html,
    clean_questions,
    default_html,
)
from tests.conftest import Handler, MakeClient
from tests.test_admin import SSO, _login
from tests.test_auth import FakeProvider

MockHttp = Callable[[Handler], None]


def test_default_text_names_the_bot_and_warns_it_can_be_wrong() -> None:
    text = default_html("Hackbot <3")
    assert "Hackbot &lt;3 is an AI and can make mistakes" in text
    assert "have you ever asked a human a question?" in text
    assert clean_html(text) == text.strip()


def test_clean_html_keeps_formatting_and_drops_anything_that_runs() -> None:
    dirty = (
        '<h3 style="color:red">Hi</h3><p onclick="x()">a <b>b</b> <em>c</em></p>'
        "<script>alert(1)</script><img src=x onerror=alert(1)>"
        '<a href="javascript:alert(1)">bad</a> <a href="https://example.org">good</a>'
        "<!-- note --><iframe src=https://example.org></iframe>"
    )
    assert clean_html(dirty) == (
        "<h3>Hi</h3><p>a <b>b</b> <em>c</em></p>"
        '<a rel="noopener noreferrer">bad</a> '
        '<a href="https://example.org" rel="noopener noreferrer">good</a>'
    )


def test_clean_html_keeps_the_lines_an_editor_makes_with_divs() -> None:
    assert clean_html('<div class="x">one</div><div>two<br></div>') == (
        "<div>one</div><div>two<br></div>"
    )


def test_clean_questions_trims_and_drops_blanks_and_repeats() -> None:
    assert clean_questions(["  Where  is\nthe laser? ", "", "   ", "Where is the laser?", "b"]) == [
        "Where is the laser?",
        "b",
    ]


def test_everyone_sees_the_default_sidebar(make_client: MakeClient) -> None:
    with make_client(bot_name="Hackbot") as client:
        data = client.get("/api/sidebar").json()
    assert data["is_default"] is True
    assert data["html"] == default_html("Hackbot")
    assert data["questions"] == list(DEFAULT_QUESTIONS)
    assert data["updated_at"] is None


def test_an_admin_saves_and_resets_the_sidebar(make_client: MakeClient) -> None:
    with make_client() as client:
        saved = client.put(
            "/api/sidebar",
            json={
                "html": (
                    '<p>Ask <a href="https://wiki.example.org">the wiki</a></p><script>x</script>'
                ),
                "questions": [" One? ", "", "Two?"],
            },
        )
        assert saved.status_code == 200
        data = saved.json()
        assert data["is_default"] is False
        assert data["html"] == (
            '<p>Ask <a href="https://wiki.example.org" rel="noopener noreferrer">the wiki</a></p>'
        )
        assert data["questions"] == ["One?", "Two?"]
        assert data["updated_at"] is not None
        assert client.get("/api/sidebar").json() == data

        reset = client.delete("/api/sidebar").json()
        assert reset["is_default"] is True
        assert reset["questions"] == list(DEFAULT_QUESTIONS)


def test_too_many_questions_or_too_much_text_is_refused(make_client: MakeClient) -> None:
    with make_client() as client:
        many = client.put(
            "/api/sidebar", json={"html": "", "questions": ["q"] * (MAX_QUESTIONS + 1)}
        )
        assert many.status_code == 422
        long = client.put("/api/sidebar", json={"html": "x" * 20_001, "questions": []})
        assert long.status_code == 422
        assert client.get("/api/sidebar").json()["is_default"] is True


def test_members_read_the_sidebar_and_only_admins_change_it(
    make_client: MakeClient, mock_http: MockHttp
) -> None:
    provider = FakeProvider()
    mock_http(provider.handler)
    with make_client(**SSO) as alice, make_client(**SSO) as bob:
        _login(alice, provider, "alice", ["chat-admins"])
        _login(bob, provider, "bob", ["members"])
        assert bob.get("/api/sidebar").status_code == 200
        body = {"html": "<p>Mine</p>", "questions": []}
        assert bob.put("/api/sidebar", json=body).status_code == 403
        assert bob.delete("/api/sidebar").status_code == 403

        assert alice.put("/api/sidebar", json=body).status_code == 200
        data = bob.get("/api/sidebar").json()
        assert data["html"] == "<p>Mine</p>"
        assert data["updated_by"] == "alice"


def test_the_default_text_names_the_parts_inventory_only_when_there_is_one(
    make_client: MakeClient,
) -> None:
    assert "parts inventory" not in default_html("Bot")
    with make_client(partdb_url="http://parts.local", partdb_api_token="t") as client:  # noqa: S106
        assert "Part-DB, the parts inventory" in client.get("/api/sidebar").json()["html"]
