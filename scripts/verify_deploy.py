"""배포 뒤 확인: 데이터셋에 없는 새 대화를 배포된 서비스(태그 주소)에 보내고, 도구 결과가 있는데 거절한 답을 센다.

- 사용자 유형마다 Supabase 익명 로그인을 한 번 해서(테스트용 익명 사용자) 그 토큰으로 대화한다.
  AUTH=supabase 인 staging 용이다. 끝나면 그 사용자의 대화, 기억, 약속을 지운다(DELETE /api/data).
- 같은 대화를 --base 를 바꿔 이전 리비전과 새 리비전에 한 번씩 보내면, Langfuse 에서 version 으로 나눠 비교할 수 있다.
- 결과(답 원문 포함)는 --out 에만 쓴다(sim-out/, 저장소에 올리지 않는다). 화면에는 개수만 출력한다.

실행:
  python scripts/verify_deploy.py --base https://<태그>---<서비스>.a.run.app --out sim-out/verify-new.jsonl
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import httpx

SCENARIOS = [
    {"id": "hiker", "location": "서울",
     "character": {"name": "하루", "relationship": "친구", "traits": ["다정함", "장난스러움"], "speech": "반말", "emoji": "가끔"},
     "messages": ["주말에 등산 갈까 하는데 토요일 서울 날씨 괜찮아?", "일요일은 어때?", "미세먼지도 알려줘", "고마워 ㅎㅎ",
                  "다음 주 수요일 날씨도 알려줘", "울산은?"]},
    {"id": "commuter", "location": "대구",
     "character": {"name": "민트", "relationship": "동료", "traits": ["차분함", "꼼꼼함"], "speech": "존댓말", "emoji": "안 씀"},
     "messages": ["내일 대구 출근길에 우산 필요할까요?", "모레 기온은요?", "청주 미세먼지는 어때요?", "요즘 회사 일이 너무 많아요",
                  "이번 달 공휴일 언제예요?"]},
    {"id": "homebody", "location": "인천",
     "character": {"name": "몽", "relationship": "친구", "traits": ["장난스러움", "엉뚱함"], "speech": "반말", "emoji": "자주"},
     "messages": ["인천 오늘 추워?", "바람 많이 불어?", "내일 빨래 널어도 될까", "오늘 저녁 뭐 먹지", "환기해도 돼? 공기 어때",
                  "LA 날씨는?"]},
    {"id": "traveler", "location": "서울",
     "character": {"name": "콩이", "relationship": "선배", "traits": ["직설적", "열정적"], "speech": "반말", "emoji": "자주"},
     "messages": ["전주 놀러 가려는데 이번 주말 전주 날씨 어때?", "비 오면 실내 데이트 코스 추천해줘", "전주 미세먼지 괜찮아?",
                  "다음 공휴일 언제야?", "그날 서울 날씨도 알 수 있어?"]},
    {"id": "parent2", "location": "창원",
     "character": {"name": "소라", "relationship": "비서", "traits": ["다정함", "꼼꼼함"], "speech": "존댓말", "emoji": "가끔"},
     "messages": ["오늘 창원 날씨 어때요? 아이 데리고 산책 가려고요", "내일은요?", "모레 미세먼지 예보 알려 주세요",
                  "아이가 감기 기운이 있어요", "다음 주 월요일 아침 9시에 병원 가라고 알려 주세요"]},
]

INFO_TOOLS = {"get_weather", "get_air_quality", "get_holidays"}
REFUSAL = re.compile(
    r"(날씨|예보|기온|미세먼지|공휴일|휴일)[^.!?\n]{0,15}"
    r"(확인할 수 없|확인할 수가 없|확인이 어렵|알 수 없|알 수가 없|모르겠|몰라|알려줄 수 없|알려 줄 수 없|알려드리지 못|알려드릴 수 없|"
    r"말해줄 수 없|말해 줄 수 없|제공할 수 없|제공하지 못)"
    r"|(날씨 ?앱|웹사이트|사이트)에서 확인")


def anon_token(client, base):
    config = client.get(f"{base}/api/config").json()
    url = config.get("supabase_url") or config.get("supabaseUrl")
    key = config.get("supabase_publishable_key") or config.get("supabaseKey") or config.get("supabase_key")
    r = client.post(f"{url}/auth/v1/signup", json={}, headers={"apikey": key, "Content-Type": "application/json"})
    r.raise_for_status()
    return r.json()["access_token"]


def send(client, base, headers, message):
    out = {"message": message, "reply": "", "tools": [], "error": None}
    start = time.perf_counter()
    with client.stream("POST", f"{base}/api/chat", json={"message": message}, headers=headers) as response:
        if response.status_code != 200:
            response.read()
            out["error"] = f"HTTP {response.status_code}"
            return out
        for line in response.iter_lines():
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("type") == "delta":
                out["reply"] += event["text"]
            elif event.get("type") == "tool":
                out["tools"].append({"name": event["name"], "ok": event["ok"]})
            elif event.get("type") == "error":
                out["error"] = event.get("message")
    out["seconds"] = round(time.perf_counter() - start, 2)
    out["info_ok"] = any(t["ok"] and t["name"] in INFO_TOOLS for t in out["tools"])
    out["refused"] = bool(REFUSAL.search(out["reply"]))
    return out


def main():
    parser = argparse.ArgumentParser(description="배포된 서비스에 새 대화를 보내 거절 횟수를 센다.")
    parser.add_argument("--base", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    base = args.base.rstrip("/")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    version = httpx.get(f"{base}/version", timeout=30).json()
    rows = []
    with httpx.Client(timeout=httpx.Timeout(120, connect=10)) as client:
        for sc in SCENARIOS:
            headers = {"Authorization": f"Bearer {anon_token(client, base)}"}
            client.put(f"{base}/api/character", json=sc["character"], headers=headers).raise_for_status()
            client.put(f"{base}/api/settings", json={"location": sc["location"]}, headers=headers).raise_for_status()
            for turn, message in enumerate(sc["messages"], 1):
                row = send(client, base, headers, message)
                row.update(scenario=sc["id"], turn=turn, revision=version.get("revision"))
                rows.append(row)
            client.delete(f"{base}/api/data", headers=headers).raise_for_status()

    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    info = [r for r in rows if r["info_ok"]]
    print(json.dumps({
        "revision": version.get("revision"), "turns": len(rows), "errors": sum(bool(r["error"]) for r in rows),
        "info_tool_ok_turns": len(info), "refused_with_tool_result": sum(r["refused"] for r in info),
        "refused_any": sum(r["refused"] for r in rows),
        "avg_seconds": round(sum(r.get("seconds", 0) for r in rows) / len(rows), 2),
    }, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
