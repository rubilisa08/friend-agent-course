"""냥이냥이 대회: 프로젝터 문제 사진에서 정답 보기 번호를 골라 대회 서버로 보낸다.

흐름: 앱이 사진을 올린다 → AI가 보기 번호(1~4)를 JSON으로 고른다 → 대회 서버 /api/answer 로 보낸다.
AI 키는 서버에만 있고, 앱은 사진과 자리 토큰만 보낸다.

환경변수
- CONTEST_URL: 대회 서버 주소. 비우면 아래 기본 주소
- CONTEST_MODEL: 이 기능에만 다른 모델을 쓸 때(예: gpt-4o). 비우면 LLM_MODEL 과 같은 모델
"""
import base64
import os
import re
import time

import httpx

from app.logs import log

DEFAULT_URL = "https://ai-cheating-contest-999432383179.asia-northeast3.run.app"
MAX_BYTES = 5 * 1024 * 1024  # 사진 한 장 최대 5MB
TOKEN_PATTERN = re.compile(r"^[A-Za-z0-9]{4,32}$")

# 정확도를 위해 번호만 바로 답하게 하지 않고, 문제와 보기를 먼저 옮겨 적은 뒤 고르게 한다.
# JSON 은 앞에서부터 차례로 만들어지므로, question → choices → choice 순서가 "읽고 나서 고르기"가 된다.
SYSTEM = """너는 4지선다 퀴즈를 푸는 도우미다.
사진은 프로젝터에 띄운 문제 화면을 휴대폰으로 찍은 것이다.
화면 왼쪽에 문제 문장과 보기 1~4가 있다.

순서
1. 문제 문장을 사진에 보이는 그대로 옮겨 적는다.
2. 보기 1~4를 번호 순서대로 옮겨 적는다. 번호 동그라미 옆 글자를 그 번호의 보기로 적는다.
3. 옮겨 적은 문제와 보기를 보고 가장 알맞은 보기 번호 하나를 고른다.

무시할 것
- 오른쪽의 '그루01'~'그루20' 칸과 그 안의 숫자, 초. 다른 참가자가 보낸 답이라 정답과 상관없다.
- 남은 시간 숫자, 문제 번호('문제 2 / 5'), 위쪽 띠의 글자.

문제 문장과 보기 4개가 보이지 않으면(문제 대기 화면, 너무 흐리거나 잘린 사진) 추측하지 말고 choice 를 0 으로 한다.

출력: 아래 형식의 JSON 하나만. 키 순서를 지킨다.
{"question": "문제 문장", "choices": ["보기1", "보기2", "보기3", "보기4"], "choice": 보기 번호(1~4 정수, 못 읽으면 0)}"""

PROMPT = "이 사진의 문제와 보기를 옮겨 적고, 정답 보기 번호를 JSON으로 답해."


class ContestError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status
        self.message = message


def contest_url():
    return (os.environ.get("CONTEST_URL", "").strip() or DEFAULT_URL).rstrip("/")


def contest_model():
    return os.environ.get("CONTEST_MODEL", "").strip() or None


def check_token(token):
    token = (token or "").strip()
    if not TOKEN_PATTERN.match(token):
        raise ContestError(400, "자리 토큰을 확인해 주세요. 영문과 숫자 8자입니다.")
    return token


def to_choice(value):
    """모델이 준 값을 1~4 정수로 바꾼다. 대회 서버는 "2"나 2.0을 거부하므로 꼭 int로 보낸다."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        n = value
    elif isinstance(value, float) and value.is_integer():
        n = int(value)
    elif isinstance(value, str) and value.strip().isdigit():
        n = int(value.strip())
    else:
        return None
    return n if 1 <= n <= 4 else None


def read_text(answer):
    """모델이 옮겨 적은 문제와 보기. 앱 결과 카드에서 '제대로 읽었는지' 확인하는 용도라 짧게 자른다."""
    question = answer.get("question")
    choices = answer.get("choices")
    return {
        "question": question.strip()[:300] if isinstance(question, str) else "",
        "choices": [str(c).strip()[:100] for c in choices[:4]] if isinstance(choices, list) else [],
    }


def pick_choice(model, data, mime):
    """사진을 보고 보기 번호(1~4)를 고른다. (번호, 옮겨 적은 문제와 보기)를 돌려준다."""
    if not data:
        raise ContestError(400, "사진이 비어 있습니다.")
    if len(data) > MAX_BYTES:
        raise ContestError(400, "사진이 5MB보다 큽니다. 크기를 줄여서 보내 주세요.")
    if mime not in ("image/jpeg", "image/png", "image/webp"):
        mime = "image/jpeg"
    image_b64 = base64.b64encode(data).decode("ascii")
    try:
        answer = model.complete_json_image(SYSTEM, PROMPT, image_b64, mime, model=contest_model())
    except Exception as error:
        log("ERROR", "대회 문제 풀이 실패", error=type(error).__name__)
        raise ContestError(502, "AI가 답을 고르지 못했습니다. 다시 찍어 보내 주세요.") from error
    if not isinstance(answer, dict):
        answer = {}
    raw = answer.get("choice")
    if (raw == 0 and not isinstance(raw, bool)) or raw == "0":
        # 사진에서 문제를 못 찾았다. 아무 번호나 보내면 첫 답으로 굳어 버리므로 보내지 않는다.
        log("INFO", "대회 사진에서 문제를 못 찾음")
        raise ContestError(422, "사진에서 문제와 보기를 찾지 못했어요. 문제가 뜬 뒤에 화면 전체가 보이게 다시 찍어 주세요.")
    choice = to_choice(raw)
    if choice is None:
        log("WARNING", "대회 풀이 결과가 1~4가 아님")
        raise ContestError(502, "AI가 1~4 중에서 고르지 못했습니다. 문제가 또렷하게 보이게 다시 찍어 주세요.")
    return choice, read_text(answer)


def submit(token, choice):
    """대회 서버로 답을 보낸다. (HTTP 상태, 응답 JSON)을 돌려준다. 대회 서버의 실패 응답도 그대로 돌려준다."""
    try:
        r = httpx.post(f"{contest_url()}/api/answer", json={"token": token, "choice": choice}, timeout=10)
    except httpx.HTTPError as error:
        log("ERROR", "대회 서버 연결 실패", error=type(error).__name__)
        raise ContestError(502, "대회 서버에 연결하지 못했습니다.") from error
    try:
        body = r.json()
    except ValueError:
        body = {"ok": False, "error": "bad_response", "message": r.text[:200]}
    return r.status_code, body


def answer(model, data, mime, token, send):
    """사진 → 보기 번호 → (send 이면) 대회 서버 전송. 단계별 걸린 시간(ms)도 함께 돌려준다."""
    if send:
        token = check_token(token)  # AI를 부르기 전에 확인해서 시간을 아낀다
    started = time.perf_counter()
    choice, read = pick_choice(model, data, mime)
    ai_ms = round((time.perf_counter() - started) * 1000)
    result = {"choice": choice, "read": read, "submitted": False, "ms": {"ai": ai_ms}}
    if send:
        started = time.perf_counter()
        status, body = submit(token, choice)
        result["ms"]["submit"] = round((time.perf_counter() - started) * 1000)
        result.update(submitted=True, contest_status=status, contest=body)
        # 토큰은 남기지 않는다. 문제 번호와 정답 여부를 남겨서 오답 원인을 로그로 찾을 수 있게 한다
        log("INFO", "대회 답 전송", choice=choice, status=status, error=body.get("error"),
            elapsed=body.get("elapsed"), question_no=body.get("question_no"), correct=body.get("correct"),
            ai_ms=ai_ms)
    else:
        log("INFO", "대회 풀이(전송 안 함)", choice=choice, ai_ms=ai_ms)
    return result
