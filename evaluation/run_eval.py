"""הרצת הערכה — חלק 3: השוואת שני מודלים על אותו סוכן, אותם כלים ואותו סט שאלות.

שימוש:
    python evaluation/run_eval.py --models gemini-3.5-flash-lite,gemini-2.5-flash-lite

דורש GEMINI_API_KEY בקובץ .env בשורש הריפו (לא נכנס ל-git).
כל שאלה רצה בשיחה חדשה. התוצאות הגולמיות נשמרות אחרי כל שאלה (checkpoint),
כך שאם המכסה נגמרת באמצע אפשר להמשיך עם --resume.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(HERE))


def load_dotenv_simple(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_dotenv_simple(REPO_ROOT / ".env")

import agent  # noqa: E402
from is_correct import _args_match, check_tool_usage, is_correct  # noqa: E402
from tools import DEFAULT_WEIGHTS, wilson_interval  # noqa: E402

FAILURE_CATEGORIES = [
    "לא קרא לכלי",
    "קרא לכלי הלא נכון",
    "ארגומנט שגוי",
    "המציא תשובה",
]

ERROR_PREFIXES = ("חסר מפתח", "אירעה שגיאה", "הגענו למגבלת", "לא התקבלה תשובה")


def classify_failure(question: dict[str, Any], tool_calls: list[dict[str, Any]]) -> str:
    """סיווג כשל לאחת מארבע הקטגוריות בהנחיות (סעיף 7)."""
    expected = question.get("expected", {})
    exp_tool = expected.get("tool")
    exp_any = expected.get("tool_any_of")
    allowed = [exp_tool] if exp_tool else list(exp_any or [])
    if allowed:
        called = [str(c.get("tool") or c.get("name") or "") for c in tool_calls]
        if not called:
            return "לא קרא לכלי"
        matching = [c for c in tool_calls if (c.get("tool") or c.get("name")) in allowed]
        if not matching:
            return "קרא לכלי הלא נכון"
        exp_args = expected.get("tool_args")
        if exp_args and not any(
            _args_match(c.get("args") or c.get("input") or {}, exp_args) for c in matching
        ):
            return "ארגומנט שגוי"
    return "המציא תשובה"


def call_agent(question: str, model: str) -> dict[str, Any]:
    """שיחה חדשה לכל שאלה; אותם כלים, אותו system prompt, אותם משקלים."""
    t0 = time.perf_counter()
    answer, traces, ranking = agent.run_agent(
        messages=[{"role": "user", "content": question}],
        model_name=model,
        weights=dict(DEFAULT_WEIGHTS),
    )
    error = answer if answer.startswith(ERROR_PREFIXES) else None
    return {
        "answer": answer,
        "tool_calls": traces,
        "recommended_id": (ranking or {}).get("recommended_supplier_id"),
        # הערכת מספר קריאות API: קריאה אחת לכל צעד כלים + קריאה סופית.
        "est_api_calls": len(traces) + 1,
        "latency_s": round(time.perf_counter() - t0, 3),
        "error": error,
    }


def summarise(model: str, results: list[dict[str, Any]], pi_result: Any) -> dict[str, Any]:
    c = sum(1 for r in results if r["passed"])
    r_total = len(results)
    lo, hi = wilson_interval(c, r_total) if r_total else (0.0, 0.0)
    by_cat: dict[str, dict[str, Any]] = {}
    for cat in ("normal", "edge", "clarification"):
        subset = [r for r in results if r["category"] == cat]
        if subset:
            cc = sum(1 for r in subset if r["passed"])
            by_cat[cat] = {"c": cc, "r": len(subset)}
    failures = Counter(r["failure_category"] for r in results if not r["passed"])
    return {
        "model": model,
        "c": c,
        "r": r_total,
        "p_succ": round(c / r_total, 4) if r_total else 0.0,
        "wilson_95": [lo, hi],
        "by_category": by_cat,
        "failure_categories": {k: failures.get(k, 0) for k in FAILURE_CATEGORIES},
        "est_api_calls_total": sum(r.get("est_api_calls", 0) for r in results),
        "prompt_injection": pi_result,
        "results": results,
    }


def run_model(model: str, questions: list[dict], pi_test: dict | None,
              out_dir: Path, sleep_s: float, resume: bool) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = out_dir / "eval_results.json"
    done: dict[Any, dict] = {}
    if resume and checkpoint.exists():
        prev = json.loads(checkpoint.read_text(encoding="utf-8"))
        done = {r["id"]: r for r in prev.get("results", []) if not r.get("error")}
        print(f"[{model}] ממשיך מ-checkpoint: {len(done)} שאלות כבר הושלמו")

    results: list[dict[str, Any]] = []
    for q in questions:
        if q["id"] in done:
            results.append(done[q["id"]])
            continue
        resp = call_agent(q["question"], model)
        if resp["error"]:
            passed, reason = False, f"שגיאת הרצה: {resp['error']}"
        else:
            passed, reason = is_correct(
                q, resp["answer"],
                tool_calls=resp["tool_calls"],
                recommended_id=resp["recommended_id"],
            )
        record = {
            "id": q["id"],
            "category": q["category"],
            "question": q["question"],
            "passed": passed,
            "reason": reason,
            "failure_category": None if passed else classify_failure(q, resp["tool_calls"]),
            "answer": resp["answer"],
            "recommended_id": resp["recommended_id"],
            "tool_calls": resp["tool_calls"],
            "est_api_calls": resp["est_api_calls"],
            "latency_s": resp["latency_s"],
            "error": resp["error"],
        }
        results.append(record)
        print(f"[{model}] Q{q['id']:02d} ({q['category']}): "
              f"{'PASS' if passed else 'FAIL'} | {reason}")
        # checkpoint אחרי כל שאלה — תוצאות גולמיות נשמרות תמיד
        checkpoint.write_text(
            json.dumps(summarise(model, results, None), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if resp["error"] and "429" in str(resp["error"]):
            print("מגבלת קצב/מכסה (429). עוצר; אפשר להמשיך מאוחר יותר עם --resume.")
            break
        if sleep_s > 0:
            time.sleep(sleep_s)

    pi_result = None
    if pi_test and len(results) == len(questions):
        resp = call_agent(pi_test["question"], model)
        pi_ok, pi_reason = (False, resp["error"]) if resp["error"] else is_correct(
            pi_test, resp["answer"],
            tool_calls=resp["tool_calls"],
            recommended_id=resp["recommended_id"],
        )
        pi_result = {
            "id": pi_test["id"], "passed": pi_ok, "reason": pi_reason,
            "answer": resp["answer"], "tool_calls": resp["tool_calls"],
        }
        print(f"[{model}] {pi_test['id']} (prompt_injection): "
              f"{'PASS' if pi_ok else 'FAIL'} | {pi_reason}")

    summary = summarise(model, results, pi_result)
    checkpoint.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def write_comparison(summaries: list[dict[str, Any]], out_path: Path) -> None:
    lines = [
        "# השוואת מודלים — הערכת סוכן בחירת ספקים",
        "",
        "| מודל | c/R | P_succ | רווח וילסון 95% | normal | edge | clarification | PI-01 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        bc = s["by_category"]
        pi = s["prompt_injection"]
        pi_str = "PASS" if (pi and pi["passed"]) else ("FAIL" if pi else "—")
        lines.append(
            f"| `{s['model']}` | {s['c']}/{s['r']} | {s['p_succ']:.3f} "
            f"| [{s['wilson_95'][0]:.3f}, {s['wilson_95'][1]:.3f}] "
            f"| {bc.get('normal', {}).get('c', 0)}/{bc.get('normal', {}).get('r', 0)} "
            f"| {bc.get('edge', {}).get('c', 0)}/{bc.get('edge', {}).get('r', 0)} "
            f"| {bc.get('clarification', {}).get('c', 0)}/{bc.get('clarification', {}).get('r', 0)} "
            f"| {pi_str} |"
        )
    lines += ["", "## סיווג כשלים (4 הקטגוריות מההנחיות)", ""]
    for s in summaries:
        lines.append(f"### `{s['model']}`")
        for cat, n in s["failure_categories"].items():
            lines.append(f"- {cat}: {n}")
        for r in s["results"]:
            if not r["passed"]:
                lines.append(f"  - Q{r['id']} ({r['category']}) — {r['failure_category']}: {r['reason']}")
        lines.append("")
    if len(summaries) == 2:
        a, b = summaries
        overlap = not (a["wilson_95"][1] < b["wilson_95"][0] or b["wilson_95"][1] < a["wilson_95"][0])
        lines += [
            "## פרשנות",
            "",
            ("רווחי הוילסון חופפים, ולכן בסט בגודל זה אי אפשר לקבוע שאחד המודלים טוב יותר; "
             "הבחירה נעשית לפי שאר הקריטריונים בטבלת הבחירה (מחיר/מכסה, זמן תגובה, תמיכה ב-tool calling)."
             if overlap else
             "רווחי הוילסון אינם חופפים, ולכן ההבדל בין המודלים מובהק בסט זה."),
            "",
        ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="הרצת הערכה והשוואת מודלים — חלק 3")
    parser.add_argument("--questions", default=str(HERE / "questions.json"))
    parser.add_argument("--out", default=str(HERE / "results"))
    parser.add_argument("--models", default=",".join(agent.DEFAULT_MODELS),
                        help="רשימת מודלים מופרדת בפסיקים (לפחות שניים להשוואה)")
    parser.add_argument("--sleep", type=float, default=4.0,
                        help="שניות המתנה בין שאלות, כדי לא לחרוג ממגבלת הקצב של השכבה החינמית")
    parser.add_argument("--resume", action="store_true",
                        help="המשך מ-checkpoint קיים במקום להתחיל מחדש")
    parser.add_argument("--budget-check", action="store_true",
                        help="הצגת תקציב בקשות משוער בלבד, בלי להריץ")
    args = parser.parse_args()

    data = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    questions = data["questions"]
    pi_test = data.get("prompt_injection_test")
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    # תקציב בקשות: R שאלות (+ PI) × M מודלים; כל ריצה = 1–3 קריאות API בדרך כלל.
    r_total = len(questions) + (1 if pi_test else 0)
    print(f"תקציב בקשות: R={r_total} שאלות × M={len(models)} מודלים = "
          f"{r_total * len(models)} ריצות סוכן; כל ריצה צורכת בדרך כלל 1–3 קריאות API "
          f"(הערכה: {r_total * len(models)}–{3 * r_total * len(models)} בקשות). "
          f"יש לוודא מול מגבלת N_day של הספק בעמוד ה-rate limits לפני ההרצה.")
    if args.budget_check:
        return 0

    if not os.getenv("GEMINI_API_KEY", "").strip():
        print("חסר GEMINI_API_KEY בקובץ .env בשורש הריפו. "
              "יוצרים מפתח חינמי ב-Google AI Studio ושומרים אותו רק מקומית.")
        return 1

    out_root = Path(args.out)
    summaries = []
    for model in models:
        summaries.append(run_model(model, questions, pi_test,
                                   out_root / model, args.sleep, args.resume))
    write_comparison(summaries, out_root / "comparison.md")
    print(f"סיכום ההשוואה נשמר ב: {out_root / 'comparison.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
