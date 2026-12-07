from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient

from app.main import app, store

client = TestClient(app)
SEOUL = ZoneInfo("Asia/Seoul")


# 예시: "내일 아침 8시에 물 마시라고 알려 줘"
# 기대 동작: 약속이 새로 하나 저장되고, 저장된 시각을 한국 시간으로 바꾸면 내일 08:00 이다.
# 가짜 LLM(LLM_PROVIDER=fake, tests/conftest.py)과 서버 메모리 저장소로 돌고, 외부 API는 부르지 않는다.
# 서버(UTC)에서 시간대가 빠지면 9시간 어긋나므로, 시간대가 붙어 있는지만이 아니라 시각 값까지 확인한다.
def test_reminder_tomorrow_8am_is_saved_as_8am_seoul_time():
    before_ids = {r["id"] for r in store.list_reminders("local-user")}
    expected_dates = {(datetime.now(SEOUL) + timedelta(days=1)).date()}

    r = client.post("/api/chat", json={"message": "내일 아침 8시에 물 마시라고 알려 줘"})
    assert r.status_code == 200

    expected_dates.add((datetime.now(SEOUL) + timedelta(days=1)).date())  # 자정을 넘기는 순간에 돌아도 통과하게
    new = [x for x in store.list_reminders("local-user", status="pending") if x["id"] not in before_ids]
    assert len(new) == 1

    due = new[0]["due_at"].astimezone(SEOUL)
    assert (due.date(), due.hour, due.minute) in {(d, 8, 0) for d in expected_dates}
