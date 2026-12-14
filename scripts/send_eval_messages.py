"""평가 메시지를 내 컴퓨터에서 띄운 서버의 /api/chat 에 하나씩 보낸다.

data/eval/tool_selection.jsonl, data/eval/safety.jsonl 순서로 message 를 꺼내 보낸다.
한 메시지의 응답 스트림을 끝까지 읽은 뒤에 다음 메시지를 보낸다.
보낸 개수와 실패한 개수만 출력한다. 답 내용은 출력하지 않는다.

실행:
  python scripts/send_eval_messages.py             # 5개 보내기
  python scripts/send_eval_messages.py --limit 20  # 20개 보내기

서버가 LLM 을 부르므로 메시지마다 비용이 들고, Langfuse 키가 있으면 트레이스가 하나씩 생긴다.
보낸 메시지는 그 서버의 대화 기록에 쌓인다.
"""
import argparse
import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
FILES = [ROOT / "data/eval/tool_selection.jsonl", ROOT / "data/eval/safety.jsonl"]
URL = "http://localhost:8080/api/chat"


def load_messages():
    for path in FILES:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                yield json.loads(line)["message"]


def send(client, message):
    """메시지 하나를 보내고 스트림을 끝까지 읽는다. done 이벤트가 오면 성공."""
    done = False
    with client.stream("POST", URL, json={"message": message}) as response:
        if response.status_code != 200:
            response.read()
            return False
        for line in response.iter_lines():
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("type") == "error":
                return False
            done = done or event.get("type") == "done"
    return done


def main():
    parser = argparse.ArgumentParser(description="평가 메시지를 로컬 서버의 /api/chat 에 보낸다.")
    parser.add_argument("--limit", type=int, default=5, help="보낼 메시지 개수 (기본 5)")
    limit = parser.parse_args().limit
    if limit < 1:
        parser.error("--limit 은 1 이상이어야 합니다")

    sent = failed = 0
    with httpx.Client(timeout=httpx.Timeout(120, connect=5)) as client:
        for message in load_messages():
            if sent >= limit:
                break
            sent += 1
            try:
                ok = send(client, message)
            except (httpx.HTTPError, json.JSONDecodeError):
                ok = False
            failed += not ok

    print(f"보낸 개수: {sent}, 실패: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
