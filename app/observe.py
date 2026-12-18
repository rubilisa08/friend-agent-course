"""Langfuse 관측(트레이스)을 한곳에 모아 둔다.

- LANGFUSE_PUBLIC_KEY 와 LANGFUSE_SECRET_KEY 가 둘 다 있을 때만 켠다. 없으면 아무 일도 하지 않는
  빈 관찰(NOOP)을 돌려주므로 앱은 계측 없이 그대로 돈다. 주소는 LANGFUSE_BASE_URL 로 바꾼다.
- Langfuse SDK 로 만든 관찰만 보낸다(should_export_span=is_langfuse_span). Anthropic SDK 나 FastAPI 처럼
  라이브러리가 스스로 만드는 OpenTelemetry 기록은 보내지 않는다.
- 입력과 출력 원문은 남기되, 보내기 전에 이메일, 카드 번호, 전화번호를 가린다(mask).
- 자식 관찰은 '지금 컨텍스트'에 기대지 않고 부모 객체에서 직접 만든다. 스트리밍 응답은 조각마다
  다른 스레드에서 이어 돌 수 있어서 컨텍스트가 다음 조각까지 이어지지 않기 때문이다.
- 계측이 실패해도 대화는 계속된다. 실패는 오류 종류만 로그에 남긴다.
- 트레이스마다 user_id(로그인으로 확인한 ID, 이메일 아님), session_id(ID + 한국 날짜), environment(ENV),
  version(K_REVISION), metadata(커밋, 고른 도구, 확신도, 안전 응답 여부), tags 를 붙인다(propagate_attributes).
"""
import os
import re
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from app.logs import log

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
CARD = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")                              # 13~19자리 카드 번호
PHONE = re.compile(
    r"(?<!\d)(?:\+?82[-. ]?)?0?1[016789][-. ]?\d{3,4}[-. ]?\d{4}(?!\d)"               # 휴대전화 010-1234-5678
    r"|(?<!\d)0(?:2|[3-6][1-5]|70)[-. )]?\d{3,4}[-. ]?\d{4}(?!\d)"                    # 지역 번호 02-123-4567
)


def mask_text(text):
    text = EMAIL.sub("[이메일]", text)
    text = CARD.sub("[카드번호]", text)
    return PHONE.sub("[전화번호]", text)


def mask(*, data, **kwargs):
    """Langfuse 가 입력, 출력, 메타데이터를 보내기 전에 부르는 가리기 함수."""
    if isinstance(data, str):
        return mask_text(data)
    if isinstance(data, dict):
        return {key: mask(data=value) for key, value in data.items()}
    if isinstance(data, (list, tuple)):
        return [mask(data=value) for value in data]
    return data


def _failed(error):
    log("WARNING", "Langfuse 관측 실패", error=type(error).__name__)


class Observation:
    """관찰 하나(트레이스, span, generation). 계측이 꺼져 있으면 모든 메서드가 아무 일도 하지 않는다.

    trace 는 같은 트레이스의 관찰이 함께 쓰는 트레이스 속성(dict)이다. 자식을 만들 때 그대로 붙인다.
    """

    def __init__(self, obs=None, trace=None):
        self._obs = obs
        self._trace = trace if trace is not None else {}

    @property
    def trace_id(self):
        """이 관찰이 속한 트레이스 ID. 계측이 꺼져 있으면 None."""
        return getattr(self._obs, "trace_id", None)

    def child(self, name, as_type="span", **fields):
        if self._obs is None:
            return NOOP
        try:
            from langfuse import propagate_attributes

            with propagate_attributes(**self._trace):
                obs = self._obs.start_observation(name=name, as_type=as_type, **fields)
            return Observation(obs, self._trace)
        except Exception as error:
            _failed(error)
            return NOOP

    def add_trace_attributes(self, metadata=None, tags=None):
        """나중에 정해진 트레이스 속성을 더한다. 이 관찰과 앞으로 만들 자식 관찰에 붙는다.

        propagate_attributes 는 '지금 활성인 관찰'과 그 뒤에 만든 관찰에만 붙으므로,
        이 관찰을 잠깐 활성으로 만든 뒤 붙인다. 이미 끝난 관찰에는 거슬러 붙지 않는다.
        """
        if self._obs is None:
            return self
        try:
            from langfuse import propagate_attributes
            from opentelemetry import trace as otel_trace

            if metadata:
                self._trace["metadata"] = {**self._trace.get("metadata", {}), **metadata}
            if tags:
                self._trace["tags"] = sorted({*self._trace.get("tags", []), *tags})
            with otel_trace.use_span(self._obs._otel_span, end_on_exit=False):
                with propagate_attributes(**self._trace):
                    pass
        except Exception as error:
            _failed(error)
        return self

    def update(self, **fields):
        if self._obs is not None:
            try:
                self._obs.update(**fields)
            except Exception as error:
                _failed(error)
        return self

    def end(self, **fields):
        if self._obs is not None:
            try:
                if fields:
                    self._obs.update(**fields)
                self._obs.end()
            except Exception as error:
                _failed(error)


NOOP = Observation()
_client = None
_release = {"version": "local", "commit": "local"}


def setup(env="local", version="local", commit="local", **options):
    """키가 있으면 Langfuse 클라이언트를 만든다.

    env 는 Langfuse environment(ENV), version 은 Cloud Run 리비전(K_REVISION, 없으면 local),
    commit 은 COMMIT_SHA 다. options 는 테스트에서 내보내는 곳을 바꿀 때 쓴다.
    """
    global _client
    _client = None
    _release.update(version=version or "local", commit=commit or "local")
    public_key = os.environ.get("LANGFUSE_PUBLIC_KEY", "").strip()
    secret_key = os.environ.get("LANGFUSE_SECRET_KEY", "").strip()
    if not (public_key and secret_key):
        log("INFO", "Langfuse 키가 없어 관측을 끕니다.")
        return None
    try:
        from langfuse import Langfuse, is_langfuse_span

        _client = Langfuse(public_key=public_key, secret_key=secret_key, mask=mask,
                           should_export_span=is_langfuse_span, environment=env, **options)
        log("INFO", "Langfuse 관측을 켭니다.")
    except Exception as error:
        _failed(error)
    return _client


def trace_attributes(name, user_id):
    """트레이스에 붙일 속성. session_id 는 사용자 ID 와 한국 날짜로 만든다(하루 대화를 한 세션으로 묶는다)."""
    today = datetime.now(ZoneInfo("Asia/Seoul")).date().isoformat()
    return {"trace_name": name, "user_id": user_id, "session_id": f"{user_id}:{today}",
            "version": _release["version"], "metadata": {"commit": _release["commit"]}}


def start_trace(name, user_id, as_type="span", **fields):
    """새 트레이스를 연다. 이름은 트레이스 이름과 맨 위 관찰 이름으로 함께 쓴다.

    user_id 는 서버가 로그인으로 확인한 사용자 ID 다. 이메일은 넣지 않는다.
    """
    if _client is None:
        return NOOP
    try:
        from langfuse import propagate_attributes
        from opentelemetry import context as otel_context

        attrs = trace_attributes(name, user_id)
        # 빈 컨텍스트에서 열어, 바깥에 다른 기록이 있어도 부모 없이 새 트레이스로 시작한다
        token = otel_context.attach(otel_context.Context())
        try:
            with propagate_attributes(**attrs):
                obs = _client.start_observation(name=name, as_type=as_type, **fields)
        finally:
            otel_context.detach(token)
        return Observation(obs, attrs)
    except Exception as error:
        _failed(error)
        return NOOP


def flush():
    """모아 둔 관찰을 지금 보낸다. Cloud Run 은 응답을 닫은 뒤 CPU를 거의 주지 않으므로 응답 전에 부른다."""
    if _client is not None:
        try:
            _client.flush()
        except Exception as error:
            _failed(error)


def score(name, value, trace_id, comment=None):
    """사용자 반응을 트레이스 점수(BOOLEAN, 1 또는 0)로 보낸다. 보냈으면 True.

    키가 없거나 트레이스 ID 가 없으면 건너뛴다. 점수 ID 를 '<트레이스 ID>-<이름>' 으로 정해
    같은 메시지에 다시 반응하면 새 점수를 쌓지 않고 기존 점수를 고친다. 사유(comment)는 가린 뒤 보낸다.
    """
    if _client is None or not trace_id:
        return False
    try:
        _client.create_score(name=name, value=float(value), trace_id=trace_id, data_type="BOOLEAN",
                             score_id=f"{trace_id}-{name}", comment=mask_text(comment)[:500] if comment else None)
        return True
    except Exception as error:
        _failed(error)
        return False


def model_name(llm):
    return getattr(llm, "model", None) or "fake"


def llm_fields(llm, usage):
    """generation 에 남길 모델 이름과 입력, 출력 토큰 수. usage 는 LLM 이 채운 dict 다."""
    fields = {"model": usage.get("model") or model_name(llm)}
    if "input" in usage or "output" in usage:
        fields["usage_details"] = {"input": int(usage.get("input") or 0), "output": int(usage.get("output") or 0)}
    return fields


def now():
    return datetime.now(timezone.utc)
