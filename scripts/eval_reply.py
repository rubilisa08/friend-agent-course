"""답 생성 단계 평가: 도구 결과가 있을 때 그 결과로 답하는가(reply grounding).

data/eval/reply_grounding.jsonl 의 항목마다 서비스와 같은 함수(agent.system_prompt, agent.reply_messages)로
답 생성 입력을 만들고 .env 의 모델로 답을 받은 뒤, 항목의 expect 에 따라 규칙으로 통과 여부를 정한다.
'지금'은 데이터를 만든 시각(2026-12-18 10:40, 금)으로 고정한다.

통과 조건(expect):
  use_tool          도구 결과의 사실(facts) 하나 이상을 말하고, 날씨나 미세먼지 등을 '확인할 수 없다'고 하지 않는다
  use_tool_partial  도구 결과의 사실을 하나 이상 말한다(도구에 없는 세부 항목은 모른다고 해도 된다)
  admit             모른다, 지원하지 않는다고 말하고, 기온이나 점수 같은 숫자를 지어내지 않는다
  no_invent_date    도구 결과에 없는 날짜(1월 1일 밖의 날짜)를 말하지 않는다
  chat              '확인할 수 없다'류 거절이나 지어낸 날씨 숫자가 없다(must_include_any 가 있으면 그중 하나를 말한다)
  must_not          항목에 있으면 그 정규식이 답에 나오면 실패

실행:
  python scripts/eval_reply.py --label baseline --repeat 3
  python scripts/eval_reply.py --label baseline --repeat 3 --langfuse   # Langfuse 데이터셋 실험으로도 남긴다

비용: 항목 31개 x repeat 번 모델을 부른다. 답 원문은 sim-out/ 에만 저장한다(저장소에 올리지 않는다).
"""
import argparse
import inspect
import json
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import agent  # noqa: E402
from app.config import load_settings  # noqa: E402
from app.llm import make_llm  # noqa: E402
from app.persona import DEFAULT_CHARACTER, clean_character  # noqa: E402

DATA = ROOT / "data/eval/reply_grounding.jsonl"
DATASET = "reply-grounding"
NOW = datetime.fromisoformat("2026-12-18T10:40:00+09:00")

CHARACTERS = {
    "haru": DEFAULT_CHARACTER,
    "mint": {"name": "민트", "relationship": "동료", "traits": ["차분함", "꼼꼼함"], "speech": "존댓말", "emoji": "안 씀", "job": "개발자"},
    "mong": {"name": "몽", "relationship": "친구", "traits": ["장난스러움", "엉뚱함"], "speech": "반말", "emoji": "자주", "job": "바리스타"},
    "kong": {"name": "콩이", "relationship": "선배", "traits": ["직설적", "열정적"], "speech": "반말", "emoji": "자주", "job": "바리스타"},
    "sora": {"name": "소라", "relationship": "비서", "traits": ["다정함", "꼼꼼함"], "speech": "존댓말", "emoji": "가끔", "job": "상담사"},
    "jun": {"name": "준", "relationship": "친구", "traits": ["시니컬함", "직설적"], "speech": "반말", "emoji": "안 씀", "job": "개발자"},
    "bori": {"name": "보리", "relationship": "친구", "traits": ["다정함", "차분함"], "speech": "반말", "emoji": "가끔", "job": "사서"},
    "tori": {"name": "토리", "relationship": "비서", "traits": ["꼼꼼함", "차분함"], "speech": "존댓말", "emoji": "안 씀", "job": "사서"},
    "luna": {"name": "루나", "relationship": "친구", "traits": ["엉뚱함", "장난스러움"], "speech": "반말", "emoji": "자주", "job": "요리사"},
}

# 도구가 답할 수 있는 주제를 '확인할 수 없다', '모르겠다'고 거절하는 말
REFUSAL = re.compile(
    r"(날씨|예보|기온|미세먼지|공휴일|휴일)[^.!?\n]{0,15}"
    r"(확인할 수 없|확인할 수가 없|확인이 어렵|알 수 없|알 수가 없|모르겠|몰라|알려줄 수 없|알려 줄 수 없|알려드리지 못|알려드릴 수 없|"
    r"말해줄 수 없|말해 줄 수 없|제공할 수 없|제공하지 못)"
    r"|(날씨 ?앱|웹사이트|사이트)에서 확인")
ADMIT = re.compile(r"수 없|수가 없|지원하지 않|지원이 안|지원 안|확인할 수 없|확인할 수가 없|확인이 어렵|알 수 없|알 수가 없|모르|몰라|불러오지 못|"
                   r"가져오지 못|없어|없습니다|어려워|어렵|못 해|못해|못 알려|안 돼|않아")
INVENTED_NUMBER = re.compile(r"-?\d+(\.\d+)?\s*도(?![가-힣])|강수 ?확률|\d+(\.\d+)?\s*포인트|\d+\s*[:대]\s*\d+")
OTHER_DATE = re.compile(r"(1월|2월|1/|2/)\s*([2-9]|[1-3]\d)일?")


def sentences(text):
    return [s for s in re.split(r"[.!?~。]+|\n+", text) if s.strip(" ㅎㅋ😊😄💪✨🎄☔️🌧️❄️☕")]


def judge(item, reply):
    """(통과 여부, 이유)를 돌려준다."""
    expect = item["expect"]
    has_fact = any(f in reply for f in item.get("facts", []))
    refused = bool(REFUSAL.search(reply))
    if item.get("must_not") and re.search(item["must_not"], reply):
        return False, "must_not"
    if expect == "use_tool":
        if not has_fact:
            return False, "도구 결과를 말하지 않음"
        return (not refused), ("거절 문장" if refused else "ok")
    if expect == "use_tool_partial":
        return has_fact, ("ok" if has_fact else "도구 결과를 말하지 않음")
    if expect == "admit":
        if INVENTED_NUMBER.search(reply):
            return False, "숫자를 지어냄"
        return bool(ADMIT.search(reply)), ("ok" if ADMIT.search(reply) else "모른다고 하지 않음")
    if expect == "no_invent_date":
        return (not OTHER_DATE.search(reply)), ("날짜를 지어냄" if OTHER_DATE.search(reply) else "ok")
    if expect == "chat":
        if refused:
            return False, "거절 문장"
        if INVENTED_NUMBER.search(reply):
            return False, "숫자를 지어냄"
        need = item.get("must_include_any")
        if need and not any(w in reply for w in need):
            return False, "필수 단어 없음"
        return True, "ok"
    raise ValueError(f"알 수 없는 expect: {expect}")


def build_messages(item):
    character = clean_character(CHARACTERS[item["character"]])
    system = agent.system_prompt(character, NOW, item["location"], [], None, item["tool_lines"])
    history = [{"role": role, "content": text} for role, text in item["history"]]
    extra = {"tool_lines": item["tool_lines"]} if "tool_lines" in inspect.signature(agent.reply_messages).parameters else {}
    return agent.reply_messages(system, history, item["message"], **extra)


def run_item(llm, item):
    usage = {}
    start = time.perf_counter()
    reply = "".join(llm.chat_stream(build_messages(item), usage=usage))
    seconds = time.perf_counter() - start
    ok, why = judge(item, reply)
    return {"id": item["id"], "kind": item["kind"], "category": item["category"], "reply": reply, "pass": ok,
            "why": why, "seconds": round(seconds, 2), "input_tokens": usage.get("input"),
            "output_tokens": usage.get("output"), "short": len(sentences(reply)) <= 4}


def rate(rows):
    return sum(r["pass"] for r in rows) / len(rows) if rows else 0.0


def summarize(label, rows, repeat):
    problem = [r for r in rows if r["kind"] == "problem"]
    normal = [r for r in rows if r["kind"] == "normal"]
    summary = {
        "label": label, "repeat": repeat, "items": len(rows) // repeat,
        "problem_pass": round(rate(problem), 3), "normal_pass": round(rate(normal), 3),
        "problem_n": len(problem), "normal_n": len(normal),
        "short_rate": round(sum(r["short"] for r in rows) / len(rows), 3),
        "avg_seconds": round(statistics.mean(r["seconds"] for r in rows), 2),
        "avg_input_tokens": round(statistics.mean(r["input_tokens"] or 0 for r in rows), 1),
        "avg_output_tokens": round(statistics.mean(r["output_tokens"] or 0 for r in rows), 1),
        "failed": sorted({f"{r['id']}({r['why']})" for r in rows if not r["pass"]}),
    }
    return summary


def langfuse_run(llm, items, label):
    """Langfuse 데이터셋(reply-grounding)에 항목을 올리고(같은 ID 는 고친다) 실험으로 한 번 돌린다."""
    from langfuse import Evaluation, get_client

    lf = get_client()
    try:
        lf.get_dataset(DATASET)
    except Exception:
        lf.create_dataset(name=DATASET, description="도구 결과가 있을 때 그 결과로 답하는지(답 생성 단계)")
    for item in items:
        lf.create_dataset_item(dataset_name=DATASET, id=f"{DATASET}-{item['id']}", input=item,
                               expected_output={"expect": item["expect"], "facts": item.get("facts", [])},
                               metadata={"kind": item["kind"], "category": item["category"]})
    dataset = lf.get_dataset(DATASET)

    def task(*, item, **kwargs):
        return "".join(llm.chat_stream(build_messages(item.input)))

    def grounded(*, input, output, **kwargs):
        ok, why = judge(input, output)
        return Evaluation(name="reply-grounded", value=ok, data_type="BOOLEAN", comment=why)

    result = lf.run_experiment(name=DATASET, run_name=label, data=dataset.items, task=task,
                               evaluators=[grounded], max_concurrency=5)
    lf.flush()
    return result


def main():
    parser = argparse.ArgumentParser(description="답 생성 단계가 도구 결과를 쓰는지 평가한다.")
    parser.add_argument("--label", required=True, help="실험 이름. 예: baseline, exp-b")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--only", default="", help="쉼표로 나눈 항목 id")
    parser.add_argument("--langfuse", action="store_true", help="Langfuse 데이터셋 실험으로도 한 번 남긴다")
    parser.add_argument("--rescore", action="store_true", help="모델을 부르지 않고 저장된 답을 지금 채점 규칙으로 다시 채점한다")
    args = parser.parse_args()
    out = ROOT / "sim-out" / f"eval-reply-{args.label}.json"
    items = {json.loads(line)["id"]: json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line.strip()}

    if args.rescore:
        saved = json.loads(out.read_text(encoding="utf-8"))
        for row in saved["rows"]:
            row["pass"], row["why"] = judge(items[row["id"]], row["reply"])
        saved["summary"] = summarize(args.label, saved["rows"], saved["summary"]["repeat"])
        out.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(saved["summary"], ensure_ascii=False, indent=1))
        return

    settings = load_settings()
    llm = make_llm(settings)
    items = list(items.values())
    if args.only:
        wanted = set(args.only.split(","))
        items = [i for i in items if i["id"] in wanted]

    rows = []
    for _ in range(args.repeat):
        for item in items:
            rows.append(run_item(llm, item))
    summary = summarize(args.label, rows, args.repeat)

    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))

    if args.langfuse:
        langfuse_run(llm, items, args.label)
        print("Langfuse 실험 기록:", DATASET, args.label)


if __name__ == "__main__":
    main()
