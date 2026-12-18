"""메시지 하나를 처리하는 흐름(한 턴).

① 안전장치: 위기 표현이면 정해진 안전 응답으로 끝낸다(코드 규칙).
② 도구 선택: 모델이 도구를 0~2개 고른다. 확신이 낮으면 되묻는다(router.py).
③ 도구 실행: 날씨, 미세먼지, 공휴일, 약속(tools.py).
④ 답 생성: 캐릭터 지시문 + 기억 + 도구 결과 + 최근 대화로 답을 스트리밍한다.
⑤ 기억 정리: 답을 다 보낸 뒤 같은 요청 안에서 기억 메모와 대화 요약을 갱신한다(memory.py).
   Cloud Run 기본 설정(요청 기반 과금)에서는 응답이 끝난 뒤 CPU가 거의 주어지지 않아서,
   응답 뒤 백그라운드로 돌리면 기억 정리가 멈추거나 늦어진다. 그래서 응답을 닫기 전에 처리한다.

결과는 이벤트(dict)로 하나씩 내보낸다. show_panel 이 꺼져 있으면(production) 개발용 이벤트는 아예 만들지 않는다.

관측(observe.py): 한 턴은 chat-turn 트레이스 하나다. 그 아래에 safety, choose-tools, tool:<도구 이름>, reply,
memory-update, memory-summary 를 남긴다. 먼저 말 걸기는 greeting 트레이스 하나로 남긴다.
"""
from datetime import timedelta

from app import memory, observe, when
from app.logs import log
from app.persona import DEFAULT_CHARACTER, build_persona
from app.router import choose
from app.safety import CRISIS_REPLY, is_crisis
from app.tools import TOOLS, Context, run_tool

GREETING_GAP = timedelta(hours=6)  # 마지막 대화 뒤 이만큼 지나면 앱을 열 때 먼저 말을 건다

# 도구가 결과를 가져왔는데도 답에서 "날씨 정보를 확인할 수 없다"고 거절하는 일이 트레이스에서 반복되어
# 도구 결과 칸에 쓰는 법을 함께 적는다(docs/reply-grounding-criteria.md, scripts/eval_reply.py).
TOOL_RESULT_GUIDE = """위 결과는 방금 도구로 확인한 실제 정보다. 답은 이 결과를 근거로 한다.
- 사용자가 물은 것이 결과에 있으면 그 내용(날씨, 기온, 강수 확률, 미세먼지, 날짜, 약속)을 말해 답한다. "확인할 수 없다", "모르겠다", "앱에서 확인해 보라"고 하지 않는다.
- 결과에 없는 세부 항목(바람, 강수량, 지금 기온 등)은 없다고 짧게 말하고, 결과에 있는 정보는 함께 알려 준다. 없는 값을 지어내지 않는다.
- 결과가 "지원하지 않습니다", "불러오지 못했습니다"처럼 실패면 그렇다고 솔직하게 말한다."""


def system_prompt(character, now, location, memories, summary, tool_lines=(), clarify=False):
    parts = [build_persona(character),
             f"[지금] {when.label(now)} ({now.tzinfo}), 사용자 지역: {location}\n[달력]\n{when.calendar_hint(now)}"]
    block = memory.memory_block(memories, summary)
    if block:
        parts.append(block)
    if tool_lines:
        parts.append("[도구 결과]\n" + "\n".join(f"- {line}" for line in tool_lines) + "\n" + TOOL_RESULT_GUIDE)
    if clarify:
        parts.append("[되묻기]\n사용자가 무엇을 원하는지 확실하지 않다. 짧게 되물어서 확인한다.")
    return "\n\n".join(parts)


def reply_messages(system, history, message):
    """답 생성에 넣는 메시지 목록. 평가(scripts/eval_reply.py)도 이 함수를 그대로 쓴다."""
    return [{"role": "system", "content": system}, *history, {"role": "user", "content": message}]


def with_trace(meta, trace):
    """메시지 meta 에 트레이스 ID 를 넣는다. 사용자 반응(좋아요, 별로예요, 신고)을 이 트레이스 점수로 보낼 때 쓴다."""
    return {**meta, "trace_id": trace.trace_id} if trace.trace_id else meta


def run_turn(message, uid, llm, store, show_panel):
    turn = observe.start_trace("chat-turn", user_id=uid, input=message)
    try:
        yield from _run_turn(message, uid, llm, store, show_panel, turn)
    except Exception as error:
        turn.update(level="ERROR", status_message=type(error).__name__)
        raise
    finally:
        turn.end()


def _traced_tool(turn, tool, ctx):
    span = turn.child(f"tool:{tool['name']}", input=tool["args"])
    try:
        result = run_tool(tool["name"], tool["args"], ctx)
    except Exception as error:
        span.end(metadata={"ok": False}, level="ERROR", status_message=type(error).__name__)
        raise
    span.end(output={"summary": result.summary, "data": result.data}, metadata={"ok": result.ok},
             **({} if result.ok else {"level": "WARNING"}))
    return result


def _run_turn(message, uid, llm, store, show_panel, turn):
    settings = store.get_settings(uid)
    character = store.get_character(uid) or DEFAULT_CHARACTER
    now = when.now_in(settings["timezone"])
    memories, summary, recent = memory.build_context(store, uid)
    history = [{"role": m["role"], "content": m["content"]} for m in recent]
    store.add_message(uid, "user", message)

    # ① 위기 표현
    crisis = is_crisis(message)
    if crisis:  # 안전 응답이면 도구를 고르지 않는다
        turn.add_trace_attributes(metadata={"safety_reply": True, "tools": []}, tags=["safety"])
    else:
        turn.add_trace_attributes(metadata={"safety_reply": False})
    turn.child("safety", input=message).end(output={"crisis": crisis})
    if crisis:
        guards = ["위기 표현이 있어 캐릭터 설정과 상관없이 정해진 안전 응답을 보냈습니다."]
        if show_panel:
            yield {"type": "turn", "tools": [], "confidence": None, "reason": "", "decided_by": "rule",
                   "action": "safety", "guards": guards}
        yield {"type": "delta", "text": CRISIS_REPLY}
        saved = store.add_message(uid, "assistant", CRISIS_REPLY,
                                  with_trace({"action": "safety", "guards": guards}, turn))
        log("WARNING", "위기 표현 안전 응답")
        turn.update(output=CRISIS_REPLY)
        yield {"type": "done", "message_id": saved["id"]}
        return

    # ② 도구 선택
    choice = choose(message, history, now, settings["location"], llm, trace=turn)
    tool_names = [t["name"] for t in choice.tools]
    turn.add_trace_attributes(metadata={"tools": tool_names, "confidence": round(choice.confidence, 2)},
                              tags=tool_names)
    if show_panel:
        yield {"type": "turn", "tools": [{"name": t["name"], "label": TOOLS[t["name"]]["label"], "args": t["args"]}
                                         for t in choice.tools],
               "confidence": choice.confidence, "reason": choice.reason, "decided_by": choice.decided_by,
               "action": choice.action, "guards": choice.guards}

    # ③ 도구 실행
    ctx = Context(store, uid, settings["location"], settings["timezone"])
    results = [_traced_tool(turn, t, ctx) for t in choice.tools]
    for r in results:
        if show_panel:
            yield {"type": "tool", "name": r.name, "label": TOOLS[r.name]["label"], "ok": r.ok,
                   "summary": r.summary, "data": r.data}
        if r.ok and r.name in ("create_reminder", "cancel_reminder"):
            yield {"type": "reminder", "action": r.name, "summary": r.summary}

    # ④ 답 생성
    system = system_prompt(character, now, settings["location"], memories, summary,
                           [r.summary for r in results], clarify=choice.action == "clarify")
    if show_panel:
        yield {"type": "context", "memories": [m["text"] for m in memories],
               "summary": summary["text"] if summary else None, "recent_messages": len(history)}
    messages = reply_messages(system, history, message)
    generation = turn.child("reply", as_type="generation", model=observe.model_name(llm), input=messages)
    usage = {}
    reply = ""
    try:
        for chunk in llm.chat_stream(messages, usage=usage):
            if not reply:
                generation.update(completion_start_time=observe.now())  # 답의 첫 글자가 나온 시각
            reply += chunk
            yield {"type": "delta", "text": chunk}
    except Exception as error:
        generation.update(level="ERROR", status_message=type(error).__name__)
        raise
    finally:
        generation.end(output=reply, **observe.llm_fields(llm, usage))
    turn.update(output=reply)
    meta = {"tools": [t["name"] for t in choice.tools], "confidence": choice.confidence,
            "action": choice.action, "guards": choice.guards}
    saved = store.add_message(uid, "assistant", reply, with_trace(meta, turn))

    # ⑤ 기억 정리
    yield {"type": "memory_start"}
    changes = memory.update_memories(store, uid, message, reply, now, llm, trace=turn)
    memory.maybe_summarize(store, uid, llm, trace=turn)
    yield {"type": "memory", "added": [m["text"] for m in changes["added"]],
           "updated": [m["text"] for m in changes["updated"]], "removed": [m["text"] for m in changes["removed"]]}
    yield {"type": "done", "message_id": saved["id"]}


def greet(uid, llm, store):
    """앱을 열 때 먼저 말을 건다. 때가 된 약속이 있거나, 대화가 처음이거나, 오래 쉬었을 때만.

    약속은 '전달됨'으로 바꾸는 데 성공한 것만 전한다. 창을 두 개 열어도 같은 약속을 두 번 전하지 않는다.
    """
    settings = store.get_settings(uid)
    character = store.get_character(uid) or DEFAULT_CHARACTER
    now = when.now_in(settings["timezone"])
    due = store.claim_due_reminders(uid, now)
    last = store.recent_messages(uid, 1)
    if not due and last and now - last[-1]["created_at"] < GREETING_GAP:
        return None

    memories, summary, _ = memory.build_context(store, uid)
    lines = [f"약속 알림: '{r['text']}' ({when.label(r['due_at'].astimezone(now.tzinfo))} 예정이었음)" for r in due]
    system = system_prompt(character, now, settings["location"], memories, summary, lines)
    guide = ["사용자가 방금 앱을 열었다. 네가 먼저 1~2문장으로 말을 건다."]
    guide.append("[도구 결과]의 약속 알림을 꼭 전한다." if due else "전할 약속은 없다. 약속이나 알림 이야기를 꺼내지 않는다.")
    guide.append("기억 메모에 오늘이거나 이미 지난 일정이 있으면 어땠는지 물어본다.")
    if not last:
        guide.append("처음 만난 사이다. 이름을 넣어 짧게 자기소개를 한다.")
    system += "\n\n[먼저 말 걸기]\n" + " ".join(guide)
    messages = [{"role": "system", "content": system}, {"role": "user", "content": "(앱을 열었다. 먼저 말을 걸어 줘)"}]
    # 관측: greeting 트레이스. 모델을 부르므로 generation 으로 열어 모델 이름과 토큰 수를 남긴다.
    trace = observe.start_trace("greeting", user_id=uid, as_type="generation", model=observe.model_name(llm),
                                input=messages, metadata={"reminders": len(due)})
    trace.add_trace_attributes(metadata={"tools": [], "safety_reply": False})  # 인사는 도구 선택이 없다
    usage = {}
    try:
        text = llm.complete_text(messages, usage=usage)
    except Exception as error:
        trace.end(level="ERROR", status_message=type(error).__name__, **observe.llm_fields(llm, usage))
        raise
    trace.end(output=text, **observe.llm_fields(llm, usage))
    saved = store.add_message(uid, "assistant", text,
                              with_trace({"action": "greeting", "reminders": [r["id"] for r in due]}, trace))
    log("INFO", "먼저 말 걸기", reminders=len(due))
    return {"id": saved["id"], "text": text, "reminders": [r["text"] for r in due]}
