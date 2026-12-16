"""Two things this covers:

  1. Memory — how much of the conversation actually gets forwarded to Groq.
     A long chat should keep far more context than the old 24-message cap,
     while still refusing to send an unbounded payload (Groq's free tier
     has a tokens-per-minute budget, so one giant request would starve the
     next question).

  2. Focus — the system prompt must carry the "stay on task" rules, since
     that's the only thing keeping the tutor from becoming a chatbot.

The Groq call is faked, so no network and no API key is needed. The fake
captures the payload the app *would* have sent, which is exactly what these
assertions are about.
"""

import json


class _FakeResponse:
    """Stands in for requests.post(..., stream=True) as a context manager."""

    def __init__(self):
        self.status_code = 200

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        pass

    def iter_lines(self):
        chunk = {"choices": [{"delta": {"content": "ok"}, "finish_reason": None}]}
        yield b"data: " + json.dumps(chunk).encode()
        yield b"data: [DONE]"


class _FakeGateResponse:
    """The off-task gate's non-streaming reply — always 'allow' here, since
    these tests are about what reaches the tutor, not about the gate."""
    status_code = 200

    def raise_for_status(self):
        pass

    def json(self):
        return {"choices": [{"message": {"content": '{"violation": 0, "rationale": "ok"}'}}]}


def _capture_payload(app_module, monkeypatch):
    """Points the app at a fake Groq and returns a dict that fills in with
    the tutor's request payload once a chat request is made."""
    captured = {}

    def fake_post(url, headers=None, json=None, stream=None, timeout=None):
        if not stream:
            return _FakeGateResponse()  # the off-task gate's quick check
        captured["url"] = url
        captured["payload"] = json
        return _FakeResponse()

    monkeypatch.setattr(app_module.requests, "post", fake_post)
    # A key has to look present, or the route short-circuits before the call.
    monkeypatch.setattr(app_module, "_load_groq_api_key", lambda: "test-key-not-real")
    return captured


def _send(client, messages):
    res = client.post("/api/chat", json={
        "model": "openai/gpt-oss-20b",
        "messages": messages,
    })
    res.get_data()  # drain the stream so the worker thread finishes
    return res


def test_long_conversation_keeps_far_more_than_the_old_24_message_cap(app_module, client, monkeypatch):
    captured = _capture_payload(app_module, monkeypatch)
    convo = []
    for i in range(50):
        convo.append({"role": "user", "content": f"question number {i}"})
        convo.append({"role": "assistant", "content": f"hint number {i}"})

    _send(client, convo)

    sent = captured["payload"]["messages"]
    # first entry is always the system prompt
    forwarded = [m for m in sent if m["role"] != "system"]
    assert len(forwarded) > 24, "memory should now stretch well past the old 24-message limit"
    # the most recent turn must always survive the trim (the conversation
    # ends on the assistant's reply, so that's the last entry)
    assert "hint number 49" in forwarded[-1]["content"]
    assert "question number 49" in forwarded[-2]["content"]
    # ...and the very first turns should have been dropped
    assert not any("question number 0" == m["content"] for m in forwarded)


def test_history_is_still_capped_so_one_request_cant_eat_the_rate_limit(app_module, client, monkeypatch):
    captured = _capture_payload(app_module, monkeypatch)
    # 40 messages of 2000 characters each = 80k characters, way over budget
    convo = [{"role": "user", "content": "x" * 2000} for _ in range(40)]

    _send(client, convo)

    sent = captured["payload"]["messages"]
    forwarded = [m for m in sent if m["role"] != "system"]
    total = sum(len(m["content"]) for m in forwarded)
    assert total <= 16000, f"payload should be trimmed to the char budget, got {total}"
    assert len(forwarded) >= 1, "trimming must never empty the conversation"


def test_oldest_messages_are_the_ones_dropped(app_module, client, monkeypatch):
    captured = _capture_payload(app_module, monkeypatch)
    convo = [{"role": "user", "content": "OLDEST-MARKER " + "x" * 3000}]
    convo += [{"role": "user", "content": "y" * 3000} for _ in range(10)]
    convo += [{"role": "user", "content": "NEWEST-MARKER"}]

    _send(client, convo)

    joined = " ".join(m["content"] for m in captured["payload"]["messages"])
    assert "NEWEST-MARKER" in joined, "the newest message must always be kept"
    assert "OLDEST-MARKER " + "x" * 3000 not in joined, "the oldest message should be trimmed first"
    # ...but a short memory of how the chat started is kept, so it isn't forgotten
    assert "[MEMORY" in joined and "OLDEST-MARKER" in joined


def test_system_prompt_carries_the_stay_on_task_rules(app_module, client, monkeypatch):
    captured = _capture_payload(app_module, monkeypatch)
    _send(client, [{"role": "user", "content": "tell me a joke"}])

    system = next(m for m in captured["payload"]["messages"] if m["role"] == "system")
    text = system["content"].lower()
    assert "stay on task" in text
    assert "refuse" in text
    # the specific loopholes worth pinning down
    assert "role-play" in text or "role play" in text
    assert "ignore" in text, "prompt-injection attempts should be addressed"


def test_system_prompt_tells_the_tutor_to_use_the_conversation(app_module, client, monkeypatch):
    captured = _capture_payload(app_module, monkeypatch)
    _send(client, [{"role": "user", "content": "hi"}])

    system = next(m for m in captured["payload"]["messages"] if m["role"] == "system")
    text = system["content"].lower()
    assert "remember" in text
    assert "never re-ask" in text or "re-ask" in text


def test_short_conversations_are_passed_through_untouched(app_module, client, monkeypatch):
    captured = _capture_payload(app_module, monkeypatch)
    convo = [
        {"role": "user", "content": "what is 7 x 8?"},
        {"role": "assistant", "content": "What's 7 x 4?"},
        {"role": "user", "content": "28"},
    ]
    _send(client, convo)

    forwarded = [m for m in captured["payload"]["messages"] if m["role"] != "system"]
    assert len(forwarded) == 3, "a normal short chat shouldn't be trimmed at all"
    assert forwarded[0]["content"] == "what is 7 x 8?"
