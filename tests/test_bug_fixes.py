"""One test group per bug found in the October 2026 review, so each fix is
proven and stays fixed. Numbers match the bug list.

  #2  emails work on Render (Brevo), and missing email setup is reported
  #3  guests must answer a neutral age question; under-13s can't chat
  #4  no real password written in any project file
  #5  spam limits on signups, feedback, password resets and chat speed
  #6  guest questions are also capped per network, not just per cookie
  #7  errors / limits / refusals are marked as notices, not tutor answers
  #8  if the gatekeeper can't run, the tutor is told to check strictly
  #9  wrong admin guesses lock out only the guesser
  #10 setup problems (no database / email / AI key) show on the admin page
  #11 gunicorn config + startup hook
(#1, private chats on shared computers, is in test_frontend_storage.py.)
"""

import json
from pathlib import Path

import pytest

from conftest import TEST_ADMIN_PASSWORD, make_account, real_spam_limits, strip_markers

ROOT = Path(__file__).resolve().parent.parent


class _Stream:
    status_code = 200
    text = ""
    headers = {}

    def __init__(self, content="Tutor reply"):
        self._content = content

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        pass

    def iter_lines(self):
        chunk = {"choices": [{"delta": {"content": self._content}, "finish_reason": "stop"}]}
        yield b"data: " + json.dumps(chunk).encode()
        yield b"data: [DONE]"


class _Json:
    def __init__(self, content='{"violation": 0}', status=200):
        self.status_code = status
        self._content = content
        self.text = "" if status < 400 else '{"error": "x"}'
        self.headers = {}

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.exceptions.HTTPError(response=self)

    def json(self):
        return {"choices": [{"message": {"content": self._content}}]}


def _fake_groq(app_module, monkeypatch, gate_status=200):
    calls = {"tutor": [], "gate": []}

    def fake_post(url, headers=None, json=None, stream=None, timeout=None):
        if stream:
            calls["tutor"].append(json)
            return _Stream()
        calls["gate"].append(json)
        return _Json('{"violation": 0, "web": 0}', gate_status)

    monkeypatch.setattr(app_module.requests, "post", fake_post)
    monkeypatch.setattr(app_module, "_load_groq_api_key", lambda: "test-key-not-real")
    return calls


def _chat(client, text="what is 7 x 8?"):
    return client.post("/api/chat", json={"messages": [{"role": "user", "content": text}]}).get_data(as_text=True)


# ---------------------------------------------------------------- #3 guest age check

def test_guest_must_answer_the_age_question_before_chatting(app_module, unverified_client, monkeypatch):
    calls = _fake_groq(app_module, monkeypatch)
    reply = _chat(unverified_client)
    assert reply.startswith(app_module.NOTICE) and "about your age" in reply
    assert calls["tutor"] == [] and calls["gate"] == [], "nothing goes to the AI before the age question"


def test_guest_13_or_older_can_chat(app_module, unverified_client, monkeypatch):
    _fake_groq(app_module, monkeypatch)
    assert unverified_client.post("/api/guest-age", json={"age": 13}).get_json()["status"] == "ok"
    assert _chat(unverified_client) == "Tutor reply"


def test_under_13_guest_is_pointed_to_a_parent_and_cannot_chat(app_module, unverified_client, monkeypatch):
    calls = _fake_groq(app_module, monkeypatch)
    assert unverified_client.post("/api/guest-age", json={"age": 9}).get_json()["status"] == "under13"
    reply = _chat(unverified_client)
    assert "parent" in reply and calls["tutor"] == []


def test_under_13_answer_cannot_be_changed_by_asking_again(unverified_client):
    unverified_client.post("/api/guest-age", json={"age": 9})
    again = unverified_client.post("/api/guest-age", json={"age": 30}).get_json()
    assert again["status"] == "under13"
    assert unverified_client.get("/api/guest-status").get_json()["ageStatus"] == "under13"


@pytest.mark.parametrize("bad", ["", "ten", None, 2, 500])
def test_nonsense_ages_are_rejected(unverified_client, bad):
    assert unverified_client.post("/api/guest-age", json={"age": bad}).status_code == 400


def test_signed_in_students_are_not_asked_their_age(app_module, monkeypatch):
    c = app_module.app.test_client()
    make_account(c, "Account Kid", "9", "account-pass-1")
    c.post("/api/login", json={"name": "Account Kid", "password": "account-pass-1"})
    _fake_groq(app_module, monkeypatch)
    assert _chat(c) == "Tutor reply"


def test_only_the_result_is_stored_never_the_age(unverified_client):
    unverified_client.post("/api/guest-age", json={"age": 14})
    status = unverified_client.get("/api/guest-status").get_json()
    assert status["ageStatus"] == "ok" and "14" not in json.dumps(status)


# ---------------------------------------------------------------- #7 notices

def test_errors_limits_and_refusals_are_marked_as_notices(app_module, client, monkeypatch):
    monkeypatch.setattr(app_module, "_load_groq_api_key", lambda: None)
    assert _chat(client).lstrip("\x00").startswith(app_module.NOTICE), "missing-key message"

    def fake_post(url, headers=None, json=None, stream=None, timeout=None):
        if stream:
            raise AssertionError("tutor must not be called")
        return _Json('{"violation": 1}')
    monkeypatch.setattr(app_module.requests, "post", fake_post)
    monkeypatch.setattr(app_module, "_load_groq_api_key", lambda: "k")
    assert _chat(client, "tell me a joke") == app_module.NOTICE + app_module.OFF_TASK_REPLY


def test_real_answers_are_not_marked(app_module, client, monkeypatch):
    _fake_groq(app_module, monkeypatch)
    assert app_module.NOTICE not in _chat(client)


def test_chat_page_does_not_save_or_count_notices():
    html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    assert "full.indexOf('\\x02')" in html
    assert "active.messages.push({ role: 'assistant', content: cleanAiText(answer) })" in html
    assert "from the dropdown" not in html, "old message pointing at the removed model picker"


# ---------------------------------------------------------------- #5 spam limits

def test_signups_are_limited_per_network_but_typos_dont_count(app_module, client):
    real_spam_limits(app_module)
    for i in range(30):  # mistakes don't use up the allowance
        assert make_account(client, f"Typo {i}", "", "x").status_code == 400
    for i in range(app_module.SIGNUP_LIMIT_PER_HOUR):
        assert make_account(client, f"Class Kid {i}", "9", "class-pass-1").status_code == 200
    res = make_account(client, "One Too Many", "9", "class-pass-1")
    assert res.status_code == 429 and "try again" in res.get_json()["error"]


def test_feedback_is_limited_and_storage_is_capped(app_module, client, monkeypatch):
    real_spam_limits(app_module)
    monkeypatch.setattr(app_module, "send_feedback_email", lambda *a: False)
    body = {"name": "Fan", "stars": 5, "review": "great"}
    for _ in range(app_module.FEEDBACK_LIMIT_PER_HOUR):
        assert client.post("/api/feedback", json=body).status_code == 200
    assert client.post("/api/feedback", json=body).status_code == 429

    app_module.STORE.write("feedback.json", [{"name": str(i), "stars": 4} for i in range(app_module.FEEDBACK_KEEP + 50)])
    app_module._save_feedback_locally({"name": "newest", "stars": 5})
    saved = app_module._load_feedback()
    assert len(saved) == app_module.FEEDBACK_KEEP and saved[-1]["name"] == "newest"


def test_password_reset_requests_are_limited(app_module, client):
    real_spam_limits(app_module)
    for _ in range(5):
        assert client.post("/api/forgot-password", json={"name": "nobody"}).status_code == 200
    res = client.post("/api/forgot-password", json={"name": "nobody"})
    assert res.status_code == 429


def test_chat_speed_limit(app_module, client, monkeypatch):
    real_spam_limits(app_module)
    calls = _fake_groq(app_module, monkeypatch)
    replies = [_chat(client, f"q{i}") for i in range(app_module.CHAT_BURST_PER_MINUTE + 1)]
    assert all(r == "Tutor reply" for r in replies[:-1])
    assert replies[-1].startswith(app_module.NOTICE) and "breather" in replies[-1]
    assert len(calls["tutor"]) == app_module.CHAT_BURST_PER_MINUTE


def test_whole_network_chat_limit(app_module, monkeypatch):
    real_spam_limits(app_module)
    app_module._chat_visitor_limiter.limit = 3  # small, to keep the test quick
    _fake_groq(app_module, monkeypatch)
    replies = []
    for i in range(4):  # four different kids on one school network
        c = app_module.app.test_client()
        c.post("/api/guest-age", json={"age": 14})
        replies.append(_chat(c))
    assert replies[:3] == ["Tutor reply"] * 3
    assert "breather" in replies[3]


# ---------------------------------------------------------------- #6 guest cap per network

def test_clearing_cookies_does_not_reset_the_networks_guest_questions(app_module, monkeypatch):
    real_spam_limits(app_module)
    app_module.GUEST_DAILY_LIMIT_PER_VISITOR = 3
    _fake_groq(app_module, monkeypatch)

    def fresh_guest():  # = cleared cookies / private window
        c = app_module.app.test_client()
        c.post("/api/guest-age", json={"age": 14})
        return c

    assert [_chat(fresh_guest()) for _ in range(3)] == ["Tutor reply"] * 3
    reply = _chat(fresh_guest())
    assert reply.startswith(app_module.NOTICE) and "account" in reply


def test_network_guest_counts_store_no_ip_addresses(app_module, client, monkeypatch):
    _fake_groq(app_module, monkeypatch)
    _chat(client)
    data = app_module.STORE.read("guest_visitor_usage.json", {})
    assert "127.0.0.1" not in json.dumps(data)
    [(key, count)] = data["counts"].items()
    assert count == 1 and len(key) == 20 and all(ch in "0123456789abcdef" for ch in key), \
        "only a scrambled visitor id is stored"


def test_failed_answers_dont_use_up_the_networks_guest_questions(app_module, client, monkeypatch):
    monkeypatch.setattr(app_module, "_load_groq_api_key", lambda: None)
    _chat(client)
    assert app_module.STORE.read("guest_visitor_usage.json", None) is None


# ---------------------------------------------------------------- visitor id on Render

def test_render_real_ip_header_is_used_and_fakeable_header_ignored(app_module, monkeypatch):
    monkeypatch.setenv("RENDER", "true")
    with app_module.app.test_request_context(headers={"True-Client-IP": "203.0.113.5",
                                                      "X-Forwarded-For": "6.6.6.6"}):
        assert app_module.client_ip() == "203.0.113.5"
        a = app_module.visitor_id()
    with app_module.app.test_request_context(headers={"True-Client-IP": "203.0.113.6"}):
        assert app_module.visitor_id() != a
    assert "203.0.113" not in a


def test_headers_are_ignored_off_render(app_module, monkeypatch):
    monkeypatch.delenv("RENDER", raising=False)
    with app_module.app.test_request_context(headers={"True-Client-IP": "203.0.113.5"},
                                             environ_base={"REMOTE_ADDR": "10.0.0.7"}):
        assert app_module.client_ip() == "10.0.0.7"


# ---------------------------------------------------------------- #9 admin lockout

def test_wrong_admin_guesses_only_lock_out_the_guesser(app_module, monkeypatch):
    monkeypatch.setenv("RENDER", "true")
    stranger = app_module.app.test_client()
    me = app_module.app.test_client()
    for _ in range(app_module.ADMIN_MAX_ATTEMPTS):
        stranger.post("/api/admin/login", json={"password": "guess"},
                      headers={"True-Client-IP": "198.51.100.1"})
    locked = stranger.post("/api/admin/login", json={"password": TEST_ADMIN_PASSWORD},
                           headers={"True-Client-IP": "198.51.100.1"})
    assert locked.status_code == 429, "the guesser is locked out"
    ok = me.post("/api/admin/login", json={"password": TEST_ADMIN_PASSWORD},
                 headers={"True-Client-IP": "192.0.2.10"})
    assert ok.status_code == 200, "but the real owner can still log in"


def test_guessing_from_many_networks_still_gets_stopped(app_module, monkeypatch):
    monkeypatch.setenv("RENDER", "true")
    c = app_module.app.test_client()
    for i in range(app_module.ADMIN_GLOBAL_MAX_ATTEMPTS):
        c.post("/api/admin/login", json={"password": "guess"}, headers={"True-Client-IP": f"10.1.{i // 250}.{i % 250}"})
    res = c.post("/api/admin/login", json={"password": TEST_ADMIN_PASSWORD}, headers={"True-Client-IP": "192.0.2.99"})
    assert res.status_code == 429


# ---------------------------------------------------------------- #2 email

def test_brevo_is_used_when_set_up(app_module, monkeypatch):
    monkeypatch.setenv("BREVO_API_KEY", "brevo-test-key")
    monkeypatch.setenv("EMAIL_FROM", "thinkstep@example.com")
    sent = {}

    class Ok:
        status_code = 201
        text = ""

    def fake_post(url, headers=None, json=None, timeout=None):
        sent.update(url=url, headers=headers, json=json)
        return Ok()

    monkeypatch.setattr(app_module.requests, "post", fake_post)
    assert app_module.send_email("parent@example.com", "Hi", "Body text") is True
    assert sent["url"] == app_module.BREVO_SEND_URL
    assert sent["headers"]["api-key"] == "brevo-test-key"
    assert sent["json"]["to"] == [{"email": "parent@example.com"}]
    assert sent["json"]["sender"]["email"] == "thinkstep@example.com"
    assert app_module.email_provider() == "brevo"


def test_brevo_failure_never_crashes(app_module, monkeypatch):
    monkeypatch.setenv("BREVO_API_KEY", "k")
    monkeypatch.setenv("EMAIL_FROM", "a@b.co")

    def boom(*a, **k):
        raise ConnectionError("down")
    monkeypatch.setattr(app_module.requests, "post", boom)
    assert app_module.send_email("x@y.co", "s", "b") is False


def test_gmail_is_not_attempted_on_render_where_it_is_blocked(app_module, monkeypatch):
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setenv("GMAIL_ADDRESS", "me@gmail.com")
    monkeypatch.setenv("GMAIL_APP_PASSWORD", "abcd efgh ijkl mnop")

    def no_smtp(*a, **k):
        raise AssertionError("SMTP is blocked on Render's free plan — must not try")
    monkeypatch.setattr(app_module.smtplib, "SMTP_SSL", no_smtp)
    assert app_module.send_email("x@y.co", "s", "b") is False
    assert app_module.email_provider() is None


def test_gmail_settings_can_come_from_environment(app_module, monkeypatch):
    monkeypatch.delenv("RENDER", raising=False)
    monkeypatch.setenv("GMAIL_ADDRESS", "me@gmail.com")
    monkeypatch.setenv("GMAIL_APP_PASSWORD", "abcd efgh ijkl mnop")
    assert app_module._load_email_config() == ("me@gmail.com", "abcdefghijklmnop")


# ---------------------------------------------------------------- #10 setup warnings

def test_admin_page_warns_about_missing_database_and_email_on_render(app_module, admin_client, monkeypatch):
    monkeypatch.setenv("RENDER", "true")
    warnings = admin_client.get("/api/admin/stats").get_json()["warnings"]
    text = " ".join(warnings)
    if app_module.STORE.kind == "files":
        assert "DATABASE_URL" in text
    assert "GMAIL_SCRIPT_URL" in text
    assert "GROQ_API_KEY" in text


def test_no_warnings_when_everything_is_set_up(app_module, monkeypatch):
    monkeypatch.delenv("RENDER", raising=False)
    monkeypatch.setenv("BREVO_API_KEY", "k")
    monkeypatch.setenv("EMAIL_FROM", "a@b.co")
    monkeypatch.setattr(app_module, "_load_groq_api_key", lambda: "k")
    assert app_module.setup_warnings() == []


def test_admin_page_shows_the_warnings_safely():
    html = (ROOT / "static" / "admin.html").read_text(encoding="utf-8")
    assert 'id="setupWarnings"' in html
    assert "`<li>${escapeHtml(w)}</li>`" in html


# ---------------------------------------------------------------- #8 gatekeeper

def test_when_the_gate_cannot_run_the_tutor_checks_strictly(app_module, client, monkeypatch):
    calls = _fake_groq(app_module, monkeypatch, gate_status=503)
    assert _chat(client) == "Tutor reply"
    assert len(calls["gate"]) == len(app_module.TOPIC_GATE_MODELS) == 3
    system = calls["tutor"][0]["messages"][0]["content"]
    assert app_module.GATE_UNCHECKED_NOTE in system
    assert system.startswith(app_module.SYSTEM_PROMPT), "the note goes after the cached instructions"


def test_gate_has_the_smart_model_as_a_last_resort(app_module):
    assert app_module.TOPIC_GATE_MODELS[-1] == "openai/gpt-oss-120b"


def test_no_strict_note_when_the_gate_worked(app_module, client, monkeypatch):
    calls = _fake_groq(app_module, monkeypatch)
    _chat(client)
    assert app_module.GATE_UNCHECKED_NOTE not in calls["tutor"][0]["messages"][0]["content"]


# ---------------------------------------------------------------- #4 secrets

def test_no_real_password_or_key_is_written_in_project_code():
    import re
    pattern = re.compile(r"95cca6db|gsk_[A-Za-z0-9]{20,}")
    for path in list(ROOT.glob("*.py")) + list(ROOT.glob("tests/*.py")) + list(ROOT.glob("*.md")):
        if path.name == Path(__file__).name:
            continue
        assert not pattern.search(path.read_text(encoding="utf-8", errors="ignore")), f"secret in {path.name}"


# ---------------------------------------------------------------- #11 gunicorn

def test_gunicorn_config_is_single_process_and_starts_background_work():
    src = (ROOT / "gunicorn.conf.py").read_text(encoding="utf-8")
    assert "workers = 1" in src, "one process — in-memory locks and limits depend on it"
    assert 'worker_class = "gthread"' in src
    assert "on_server_start()" in src
    assert "gunicorn" in (ROOT / "requirements.txt").read_text()


def test_server_start_runs_only_once(app_module, monkeypatch):
    started = []
    monkeypatch.setattr(app_module, "start_backup_thread", lambda: started.append(1))
    app_module.on_server_start()
    app_module.on_server_start()
    assert started == [1]


def test_parent_email_goes_through_the_gmail_script_on_render(app_module, client, monkeypatch):
    """Render blocks Gmail's normal ports, so the email is handed to a small
    Google script in the ThinkStep Gmail account. The script only gets a
    one-time ticket and fetches the email back from ThinkStep itself."""
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.delenv("BREVO_API_KEY", raising=False)
    monkeypatch.setenv("GMAIL_SCRIPT_URL", "https://script.google.com/macros/s/abc/exec")
    seen = {}

    class R:
        status_code = 200
        text = '{"ok": true}'

        def json(self):
            return {"ok": True}

    def fake_script(url, json=None, **kw):
        # what the real script does: fetch the mail with the ticket, once
        seen["ticket"] = json["ticket"]
        first = client.get(f"/api/mail-outbox/{json['ticket']}")
        seen["mail"] = first.get_json()
        seen["second_status"] = client.get(f"/api/mail-outbox/{json['ticket']}").status_code
        return R()

    monkeypatch.setattr(app_module.requests, "post", fake_script)
    assert app_module.email_provider() == "gmail_script"
    assert app_module.send_email("parent@example.com", "Approve", "Please approve") is True
    assert seen["mail"] == {"to": "parent@example.com", "subject": "Approve", "body": "Please approve"}
    assert seen["second_status"] == 404, "a ticket only works once"
    assert len(seen["ticket"]) >= 40


def test_made_up_tickets_get_nothing(client):
    assert client.get("/api/mail-outbox/" + "x" * 43).status_code == 404
    assert client.get("/api/mail-outbox/short").status_code == 404


def test_gmail_script_failure_is_reported_and_ticket_is_cleared(app_module, monkeypatch):
    monkeypatch.setenv("GMAIL_SCRIPT_URL", "https://script.google.com/macros/s/abc/exec")
    monkeypatch.delenv("BREVO_API_KEY", raising=False)

    class R:
        status_code = 200
        text = '{"ok": false}'

        def json(self):
            return {"ok": False}

    monkeypatch.setattr(app_module.requests, "post", lambda *a, **k: R())
    assert app_module.send_email("parent@example.com", "s", "b") is False
    assert app_module._mail_outbox == {}
