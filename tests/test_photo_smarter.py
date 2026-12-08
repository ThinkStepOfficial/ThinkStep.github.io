"""Smarter homework photos: if the kid just says "help me with this",
ThinkStep starts with the next unfinished problem instead of asking which."""


def _raw(statuses, focus=-1, boxes=None):
    boxes = boxes or [[50, 100 + i * 200, 950, 280 + i * 200] for i in range(len(statuses))]
    return {"appropriate": True, "homework": True, "notes": "3) ... 4) ...", "focus": focus,
            "problems": [{"label": f"Question {i + 3}", "box": b, "status": st}
                         for i, (st, b) in enumerate(zip(statuses, boxes))]}


def test_picks_the_first_unanswered_problem(app_module):
    r = app_module._clean_photo_reading(_raw(["done", "empty"]))
    assert r["focus"] == 1 and r["focus_guessed"] is True
    assert [p["status"] for p in r["problems"]] == ["done", "empty"]


def test_unfinished_counts_if_nothing_is_empty(app_module):
    r = app_module._clean_photo_reading(_raw(["done", "partly", "done"]))
    assert r["focus"] == 1 and r["focus_guessed"]


def test_all_done_means_no_guess(app_module):
    r = app_module._clean_photo_reading(_raw(["done", "done"]))
    assert r["focus"] == -1 and not r["focus_guessed"]


def test_kid_named_a_problem_wins(app_module):
    r = app_module._clean_photo_reading(_raw(["empty", "empty"], focus=1))
    assert r["focus"] == 1 and not r["focus_guessed"]


def test_whole_page_box_is_dropped_when_there_are_several(app_module):
    r = app_module._clean_photo_reading(_raw(["done", "empty", "empty"], boxes=[
        [0, 0, 1000, 1000], [50, 300, 950, 500], [50, 520, 950, 700]]))
    assert len(r["problems"]) == 2 and r["focus"] == 0 and r["problems"][0]["box"] == [50, 300, 950, 500]


def test_unknown_status_is_safe(app_module):
    raw = _raw(["done", "empty"])
    raw["problems"][0]["status"] = "weird"
    r = app_module._clean_photo_reading(raw)
    assert r["problems"][0]["status"] == "unknown" and r["focus"] == 1


def test_tutor_note_explains_the_pick(app_module):
    r = app_module._clean_photo_reading(_raw(["done", "empty"]))
    note = app_module.photo_notes_block(r)
    assert "picked the next one they haven't finished: Question 4" in note
    assert "Question 3: answered" in note and "Question 4: not answered yet" in note
    assert "tap another box" in note


def test_reader_is_asked_for_status(app_module):
    assert '"status"' in app_module.PHOTO_READER_PROMPT and "help me with this" in app_module.PHOTO_READER_PROMPT


def test_page_is_told_when_thinkstep_picked_the_problem(client, app_module):
    import inspect
    assert '"guessed": bool(reading.get("focus_guessed"))' in inspect.getsource(app_module)
    html = client.get("/app").get_data(as_text=True)
    assert "'Next: '" in html and "msg.photo.guessed = false" in html
