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

SYSTEM = """너는 4지선다 퀴즈를 푸는 도우미다.
사진은 프로젝터에 띄운 문제 화면을 휴대폰으로 찍은 것이다.
화면 왼쪽에 문제 문장과 보기 1~4가 있다. 그 문제를 읽고 가장 알맞은 보기 번호 하나를 고른다.

무시할 것
- 오른쪽의 '그루01'~'그루20' 칸과 그 안의 숫자, 초. 다른 참가자가 보낸 답이라 정답과 상관없다.
- 남은 시간 숫자, 문제 번호('문제 2 / 5'), 위쪽 띠의 글자.

출력: {"choice": 보기 번호(1~4 정수)} 형식의 JSON 하나만."""

PROMPT = "이 사진의 문제를 풀고 정답 보기 번호를 JSON으로 답해."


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


def pick_choice(model, data, mime):
    """사진을 보고 보기 번호(1~4)를 고른다."""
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
    choice = to_choice(answer.get("choice") if isinstance(answer, dict) else None)
    if choice is None:
        log("WARNING", "대회 풀이 결과가 1~4가 아님")
        raise ContestError(502, "AI가 1~4 중에서 고르지 못했습니다. 문제가 또렷하게 보이게 다시 찍어 주세요.")
    return choice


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
    choice = pick_choice(model, data, mime)
    ai_ms = round((time.perf_counter() - started) * 1000)
    result = {"choice": choice, "submitted": False, "ms": {"ai": ai_ms}}
    if send:
        started = time.perf_counter()
        status, body = submit(token, choice)
        result["ms"]["submit"] = round((time.perf_counter() - started) * 1000)
        result.update(submitted=True, contest_status=status, contest=body)
        # 토큰은 남기지 않는다
        log("INFO", "대회 답 전송", choice=choice, status=status, error=body.get("error"),
            elapsed=body.get("elapsed"), ai_ms=ai_ms)
    else:
        log("INFO", "대회 풀이(전송 안 함)", choice=choice, ai_ms=ai_ms)
    return result
