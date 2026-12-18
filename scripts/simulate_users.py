"""여러 사용자 유형의 대화를 로컬 서버에 보내 트레이스를 만든다(트레이스가 부족할 때 쓰는 도구).

- data/sim/scenarios.json 의 사용자 유형마다: 내 데이터를 지우고(DELETE /api/data), 캐릭터와 지역을 정한 뒤,
  메시지를 차례로 /api/chat 에 보낸다. 앞 메시지의 답을 끝까지 받은 뒤에 다음 메시지를 보낸다.
- 시나리오는 직접 만든 가상 대화다. 실제 개인정보(실명, 연락처, 주소)는 넣지 않는다.
- 결과(메시지, 답, 고른 도구, 걸린 시간, message_id)는 --out 파일에 JSON 한 줄씩 쓴다.
  답 원문이 들어 있으므로 저장소에 올리지 않는다(.gitignore 의 sim-out/).
- 로그인 없는 로컬 서버(AUTH=none)에서만 쓴다. 모든 요청이 한 사용자라서 유형마다 데이터를 지우고 시작한다.

실행:
  python scripts/simulate_users.py --out sim-out/run1.jsonl
  python scripts/simulate_users.py --only memory,reminder --out sim-out/run2.jsonl
"""
import argparse
import json
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
SCENARIOS = ROOT / "data/sim/scenarios.json"


def send(client, base, message):
    """메시지 하나를 보내고 스트림을 끝까지 읽는다."""
    out = {"message": message, "reply": "", "tools": [], "action": None, "message_id": None, "error": None}
    start = time.perf_counter()
    with client.stream("POST", f"{base}/api/chat", json={"message": message}) as response:
        if response.status_code != 200:
            response.read()
            out["error"] = f"HTTP {response.status_code}"
            return out
        for line in response.iter_lines():
            if not line.strip():
                continue
            event = json.loads(line)
            kind = event.get("type")
            if kind == "delta":
                out["reply"] += event["text"]
            elif kind == "turn":
                out["tools"] = [{"name": t["name"], "args": t["args"]} for t in event.get("tools", [])]
                out["action"] = event.get("action")
            elif kind == "done":
                out["message_id"] = event.get("message_id")
            elif kind == "error":
                out["error"] = event.get("message")
    out["seconds"] = round(time.perf_counter() - start, 2)
    return out


def main():
    parser = argparse.ArgumentParser(description="사용자 유형별 가상 대화를 로컬 서버에 보낸다.")
    parser.add_argument("--base", default="http://127.0.0.1:8080")
    parser.add_argument("--out", required=True, help="결과 JSONL 경로(저장소 밖이나 sim-out/)")
    parser.add_argument("--only", default="", help="쉼표로 나눈 시나리오 id 만 보낸다")
    parser.add_argument("--scenarios", default=str(SCENARIOS))
    args = parser.parse_args()

    scenarios = json.loads(Path(args.scenarios).read_text(encoding="utf-8"))
    only = {s for s in args.only.split(",") if s}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sent = failed = 0
    with httpx.Client(timeout=httpx.Timeout(120, connect=5)) as client, out_path.open("a", encoding="utf-8") as out:
        for sc in scenarios:
            if only and sc["id"] not in only:
                continue
            client.delete(f"{args.base}/api/data").raise_for_status()
            client.put(f"{args.base}/api/character", json=sc["character"]).raise_for_status()
            client.put(f"{args.base}/api/settings", json={"location": sc.get("location", "서울")}).raise_for_status()
            for turn, message in enumerate(sc["messages"], 1):
                result = send(client, args.base, message)
                result.update(scenario=sc["id"], turn=turn)
                out.write(json.dumps(result, ensure_ascii=False) + "\n")
                sent += 1
                failed += bool(result["error"])
            print(f"{sc['id']}: {len(sc['messages'])}턴")
    print(f"보낸 개수: {sent}, 실패: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
