"""대회 답 보내기. 가짜 AI(늘 1번)와 가짜 대회 서버로 확인한다. 실제 대회 서버로는 보내지 않는다."""
import httpx
import pytest
from fastapi.testclient import TestClient

from app import contest
from app.main import app, get_llm

client = TestClient(app)
PHOTO = {"photo": ("q.jpg", b"\xff\xd8fake-jpeg", "image/jpeg")}


class FakeResponse:
    def __init__(self, status_code, body):
        self.status_code = status_code
        self._body = body
        self.text = str(body)

    def json(self):
        return self._body


@pytest.fixture
def sent(monkeypatch):
    """대회 서버 대신 보낸 내용을 모아 두고 성공 응답을 돌려준다."""
    calls = []

    def fake_post(url, json, timeout):
        calls.append({"url": url, "json": json})
        return FakeResponse(200, {"ok": True, "mode": "practice", "question_no": 1, "choice": json["choice"],
                                  "elapsed": 3.2, "correct": True, "points": 973})

    monkeypatch.setattr(contest.httpx, "post", fake_post)
    return calls


def test_answer_is_sent_as_integer(sent):
    r = client.post("/api/contest/answer", files=PHOTO, data={"token": "ABCD1234"})
    assert r.status_code == 200
    body = r.json()
    assert body["choice"] == 1 and body["submitted"] is True
    assert body["contest_status"] == 200 and body["contest"]["points"] == 973
    assert sent[0]["url"].endswith("/api/answer")
    assert sent[0]["json"] == {"token": "ABCD1234", "choice": 1}
    assert type(sent[0]["json"]["choice"]) is int


def test_send_false_only_picks(sent):
    r = client.post("/api/contest/answer", files=PHOTO, data={"send": "false"})
    assert r.status_code == 200
    assert r.json()["submitted"] is False and r.json()["choice"] == 1
    assert sent == []


def test_bad_token_is_rejected_before_ai(sent):
    r = client.post("/api/contest/answer", files=PHOTO, data={"token": "a b"})
    assert r.status_code == 400
    assert sent == []


def test_contest_error_is_passed_through(monkeypatch):
    monkeypatch.setattr(contest.httpx, "post", lambda url, json, timeout: FakeResponse(
        409, {"ok": False, "error": "already_answered", "message": "이미 답을 보냈습니다"}))
    r = client.post("/api/contest/answer", files=PHOTO, data={"token": "ABCD1234"})
    assert r.status_code == 200
    assert r.json()["contest_status"] == 409 and r.json()["contest"]["error"] == "already_answered"


def test_contest_server_down_is_502(monkeypatch):
    def down(url, json, timeout):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(contest.httpx, "post", down)
    r = client.post("/api/contest/answer", files=PHOTO, data={"token": "ABCD1234"})
    assert r.status_code == 502


@pytest.mark.parametrize("value", [5, 0, "x", None, True, 2.5])
def test_invalid_model_choice_is_not_sent(sent, value):
    class Odd:
        def complete_json_image(self, *args, **kwargs):
            return {"choice": value}

    app.dependency_overrides[get_llm] = lambda: Odd()
    try:
        r = client.post("/api/contest/answer", files=PHOTO, data={"token": "ABCD1234"})
    finally:
        app.dependency_overrides.clear()
    assert r.status_code == 502
    assert sent == []


@pytest.mark.parametrize("value,expected", [(2, 2), ("3", 3), (4.0, 4), (" 1 ", 1)])
def test_to_choice_accepts_integer_like(value, expected):
    assert contest.to_choice(value) == expected


def test_empty_photo_is_400(sent):
    r = client.post("/api/contest/answer", files={"photo": ("q.jpg", b"", "image/jpeg")}, data={"token": "ABCD1234"})
    assert r.status_code == 400
    assert sent == []
