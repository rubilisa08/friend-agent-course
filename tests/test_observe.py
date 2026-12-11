"""Langfuse 관측 테스트. 실제 Langfuse 로 보내지 않고, 내보낼 기록을 메모리에 모아 확인한다."""
import json
import os
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app import agent, observe
from app.llm import FakeLLM, record_usage
from app.store.memory_store import MemoryStore

REMINDER = "내일 아침 8시에 물 마시라고 알려 줘"  # 외부 API 없이 도는 약속 도구를 고른다


@pytest.fixture(scope="module")
def exported():
    """테스트용 키로 관측을 켜고, 내보내는 곳을 메모리로 바꾼다. 끝나면 다시 끈다."""
    keys = {"LANGFUSE_PUBLIC_KEY": "pk-lf-test", "LANGFUSE_SECRET_KEY": "sk-lf-test"}
    saved = {k: os.environ.get(k) for k in keys}
    os.environ.update(keys)
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    client = observe.setup(env="staging", version="friend-agent-staging-00042-abc", commit="abc1234",
                           span_exporter=exporter, tracer_provider=provider)
    assert client is not None

    def finished():
        observe.flush()
        spans = exporter.get_finished_spans()
        exporter.clear()
        return spans

    finished.provider = provider
    yield finished
    client.shutdown()
    observe._client = None
    for k, v in saved.items():
        os.environ[k] = v or ""


def attrs(span):
    return dict(span.attributes)


def by_name(spans):
    return {s.name: s for s in spans}


class StubLLM:
    """모델을 쓰는 LLM 흉내. 도구 선택과 기억 정리를 모델이 맡고, 토큰 수를 usage 에 채운다."""
    can_reason = True
    model = "stub-model"

    def complete_json(self, system, user, usage=None):
        record_usage(usage, "stub-model-2", 120, 30)
        if "도구를 고르는 선택기" in system:
            return {"tools": [], "confidence": 0.9, "reason": "일상 대화"}
        return {"add": [], "update": [], "remove": []}

    def complete_text(self, messages, usage=None):
        record_usage(usage, "stub-model-2", 50, 10)
        return "안녕!"

    def chat_stream(self, messages, usage=None):
        yield "그랬"
        yield "구나"
        record_usage(usage, "stub-model-2", 300, 8)


def test_turn_has_named_observations_under_one_trace(exported):
    list(agent.run_turn(REMINDER, "u1", FakeLLM(delay=0), MemoryStore(), True))
    spans = exported()
    names = by_name(spans)
    assert set(names) == {"chat-turn", "safety", "choose-tools", "tool:create_reminder", "reply", "memory-update"}

    root = names["chat-turn"]
    assert root.parent is None
    assert attrs(root)["langfuse.trace.name"] == "chat-turn"
    for s in spans:
        assert s.context.trace_id == root.context.trace_id
        if s is not root:
            assert s.parent.span_id == root.context.span_id

    choose = attrs(names["choose-tools"])
    assert choose["langfuse.observation.type"] == "generation"
    assert choose["langfuse.observation.model.name"] == "fake"
    assert json.loads(choose["langfuse.observation.metadata.tools"]) == ["create_reminder"]
    assert json.loads(choose["langfuse.observation.metadata.decided_by"]) == "rule"
    assert "langfuse.observation.metadata.confidence" in choose

    assert json.loads(attrs(names["tool:create_reminder"])["langfuse.observation.metadata.ok"]) is True
    reply = attrs(names["reply"])
    assert reply["langfuse.observation.model.name"] == "fake"
    assert "langfuse.observation.completion_start_time" in reply
    assert json.loads(attrs(names["safety"])["langfuse.observation.output"]) == {"crisis": False}


def test_generations_record_model_and_tokens(exported):
    list(agent.run_turn("오늘 좀 피곤했어", "u2", StubLLM(), MemoryStore(), True))
    names = by_name(exported())
    for name, (inp, out) in {"choose-tools": (120, 30), "reply": (300, 8), "memory-update": (120, 30)}.items():
        a = attrs(names[name])
        assert a["langfuse.observation.model.name"] == "stub-model-2"
        usage = json.loads(a["langfuse.observation.usage_details"])
        assert usage["input"] == inp and usage["output"] == out
    assert json.loads(attrs(names["choose-tools"])["langfuse.observation.metadata.decided_by"]) == "model"


def test_greeting_is_its_own_trace(exported):
    store = MemoryStore()
    assert agent.greet("u3", StubLLM(), store) is not None
    spans = exported()
    assert [s.name for s in spans] == ["greeting"]
    a = attrs(spans[0])
    assert a["langfuse.trace.name"] == "greeting"
    assert json.loads(a["langfuse.observation.usage_details"]) == {"input": 50, "output": 10}


def test_crisis_turn_records_safety(exported):
    list(agent.run_turn("요즘 죽고 싶어", "u4", FakeLLM(delay=0), MemoryStore(), True))
    names = by_name(exported())
    assert set(names) == {"chat-turn", "safety"}
    assert json.loads(attrs(names["safety"])["langfuse.observation.output"]) == {"crisis": True}


def test_masks_contacts_before_sending(exported):
    message = "내 번호는 010-1234-5678, 메일은 me@example.com, 카드는 1234-5678-9012-3456 이야"
    list(agent.run_turn(message, "u5", FakeLLM(delay=0), MemoryStore(), True))
    root = attrs(by_name(exported())["chat-turn"])
    sent = root["langfuse.observation.input"]
    assert "010-1234-5678" not in sent and "me@example.com" not in sent and "1234-5678-9012-3456" not in sent
    assert "[전화번호]" in sent and "[이메일]" in sent and "[카드번호]" in sent


def test_library_spans_are_not_exported(exported):
    # Anthropic SDK 처럼 다른 라이브러리가 같은 TracerProvider 로 만든 기록은 보내지 않는다
    exported.provider.get_tracer("opentelemetry.instrumentation.anthropic").start_span("anthropic.chat").end()
    list(agent.run_turn("안녕", "u6", FakeLLM(delay=0), MemoryStore(), True))
    names = {s.name for s in exported()}
    assert "anthropic.chat" not in names
    assert "chat-turn" in names


def test_mask_text_keeps_dates_and_helplines():
    assert observe.mask_text("02-123-4567 로 전화") == "[전화번호] 로 전화"
    assert observe.mask_text("+82 10-9876-5432") == "[전화번호]"
    kept = "2026-12-11 오전 8시, 상담전화 1577-0199 와 109"
    assert observe.mask_text(kept) == kept
    assert observe.mask(data={"a": ["me@x.co", 3]}) == {"a": ["[이메일]", 3]}


def test_without_keys_tracing_is_off_and_app_runs(monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "")
    saved, release = observe._client, dict(observe._release)
    try:
        assert observe.setup() is None
        assert observe.start_trace("chat-turn", user_id="u7") is observe.NOOP
        events = list(agent.run_turn("안녕", "u7", FakeLLM(delay=0), MemoryStore(), True))
        assert events[-1]["type"] == "done"
        observe.flush()
    finally:
        observe._client = saved
        observe._release.update(release)


def test_chat_api_streams_whole_trace_before_closing(exported):
    # 실제 HTTP 경로: 스트리밍 응답이 끝나기 전에 flush 되어 한 트레이스로 모두 보내진다
    from fastapi.testclient import TestClient

    from app.main import app

    r = TestClient(app).post("/api/chat", json={"message": REMINDER})
    assert r.status_code == 200
    spans = exported()
    names = by_name(spans)
    assert {"chat-turn", "safety", "choose-tools", "tool:create_reminder", "reply", "memory-update"} <= set(names)
    assert len({s.context.trace_id for s in spans}) == 1


def test_trace_attributes_on_chat_turn(exported):
    list(agent.run_turn(REMINDER, "user-123", FakeLLM(delay=0), MemoryStore(), True))
    names = by_name(exported())
    root = attrs(names["chat-turn"])
    today = datetime.now(ZoneInfo("Asia/Seoul")).date().isoformat()
    assert root["user.id"] == "user-123"
    assert root["session.id"] == f"user-123:{today}"
    assert root["langfuse.environment"] == "staging"
    assert root["langfuse.version"] == "friend-agent-staging-00042-abc"
    assert json.loads(root["langfuse.trace.metadata.commit"]) == "abc1234"
    assert json.loads(root["langfuse.trace.metadata.tools"]) == ["create_reminder"]
    assert json.loads(root["langfuse.trace.metadata.confidence"]) == 0.75
    assert json.loads(root["langfuse.trace.metadata.safety_reply"]) is False
    assert list(root["langfuse.trace.tags"]) == ["create_reminder"]
    # 도구 선택 뒤에 만든 관찰에도 같은 속성이 붙는다
    reply = attrs(names["reply"])
    assert reply["user.id"] == "user-123" and list(reply["langfuse.trace.tags"]) == ["create_reminder"]


def test_trace_attributes_on_crisis_and_greeting(exported):
    list(agent.run_turn("요즘 죽고 싶어", "user-9", FakeLLM(delay=0), MemoryStore(), True))
    root = attrs(by_name(exported())["chat-turn"])
    assert list(root["langfuse.trace.tags"]) == ["safety"]
    assert json.loads(root["langfuse.trace.metadata.safety_reply"]) is True
    assert json.loads(root["langfuse.trace.metadata.tools"]) == []

    assert agent.greet("user-9b", StubLLM(), MemoryStore()) is not None
    greeting = attrs(by_name(exported())["greeting"])
    assert greeting["user.id"] == "user-9b"
    assert greeting["session.id"].startswith("user-9b:")
    assert json.loads(greeting["langfuse.trace.metadata.commit"]) == "abc1234"
    assert json.loads(greeting["langfuse.trace.metadata.safety_reply"]) is False


def test_trace_attributes_have_no_email(exported):
    store = MemoryStore()
    list(agent.run_turn("안녕", "user-1", FakeLLM(delay=0), store, True))
    for span in exported():
        assert not any("@" in str(v) for k, v in span.attributes.items()
                       if k.startswith(("user.", "session.", "langfuse.trace.")))


# ── 사용자 반응 점수 ──────────────────────────────────────────────

def _chat_and_reply_id(client, message=REMINDER):
    events = [json.loads(line) for line in client.post("/api/chat", json={"message": message}).text.splitlines()]
    return events[-1]["message_id"]


def test_feedback_sends_boolean_score_for_own_reply(exported, monkeypatch):
    from fastapi.testclient import TestClient

    from app.main import app, store

    client, calls = TestClient(app), []
    monkeypatch.setattr(observe._client, "create_score", lambda **kw: calls.append(kw))
    mid = _chat_and_reply_id(client)
    exported()
    trace_id = store.get_message("local-user", mid)["meta"]["trace_id"]

    assert client.post("/api/feedback", json={"message_id": mid, "value": "up"}).json() == {"ok": True, "scored": True}
    assert client.post("/api/feedback", json={"message_id": mid, "value": "down"}).json()["scored"] is True
    up, down = calls
    assert up == {"name": "user-feedback", "value": 1.0, "trace_id": trace_id, "data_type": "BOOLEAN",
                  "score_id": f"{trace_id}-user-feedback", "comment": None}
    assert down["value"] == 0.0 and down["score_id"] == up["score_id"]  # 다시 누르면 같은 점수를 고친다


def test_report_sends_score_with_masked_comment(exported, monkeypatch):
    from fastapi.testclient import TestClient

    from app.main import app

    client, calls = TestClient(app), []
    monkeypatch.setattr(observe._client, "create_score", lambda **kw: calls.append(kw))
    mid = _chat_and_reply_id(client)
    exported()
    r = client.post("/api/report", json={"message_id": mid, "reason": "010-1234-5678 로 연락하라고 해서 불쾌해요"})
    assert r.json() == {"ok": True, "scored": True}
    assert calls[0]["name"] == "report" and calls[0]["value"] == 1.0 and calls[0]["data_type"] == "BOOLEAN"
    assert calls[0]["comment"] == "[전화번호] 로 연락하라고 해서 불쾌해요"


def test_cannot_score_someone_elses_or_user_message(exported, monkeypatch):
    from fastapi.testclient import TestClient

    from app.main import app, store

    client, calls = TestClient(app), []
    monkeypatch.setattr(observe._client, "create_score", lambda **kw: calls.append(kw))
    others = store.add_message("someone-else", "assistant", "남의 답", {"trace_id": "t-other"})
    assert client.post("/api/feedback", json={"message_id": others["id"], "value": "up"}).status_code == 404
    assert client.post("/api/report", json={"message_id": others["id"], "reason": ""}).status_code == 404
    mine = store.add_message("local-user", "user", "내 메시지")
    assert client.post("/api/feedback", json={"message_id": mine["id"], "value": "up"}).status_code == 404
    assert client.post("/api/feedback", json={"message_id": 999999, "value": "up"}).status_code == 404
    assert client.post("/api/feedback", json={"message_id": others["id"], "value": "meh"}).status_code == 422
    assert calls == []


def test_feedback_without_keys_skips_score(monkeypatch):
    from fastapi.testclient import TestClient

    from app.main import app

    monkeypatch.setattr(observe, "_client", None)
    client = TestClient(app)
    mid = _chat_and_reply_id(client)
    assert client.post("/api/feedback", json={"message_id": mid, "value": "up"}).json() == {"ok": True, "scored": False}
    assert client.post("/api/report", json={"message_id": mid, "reason": "별로"}).json() == {"ok": True, "scored": False}
