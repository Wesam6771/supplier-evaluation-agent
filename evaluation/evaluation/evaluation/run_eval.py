from __future__ import annotations

import argparse
import json
import os
import sys
import time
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
from is_correct import _args_match, is_correct  # noqa: E402
from tools import DEFAULT_WEIGHTS, wilson_interval  # noqa: E402

MAX_EVAL_COST_USD = 0.50
MAX_RUN_COST_USD = 0.15
DEFAULT_MODEL = "claude-sonnet-4-5-20250929"

MODELS_PRICING = {
    "claude-sonnet-4-5-20250929": {"input": 3.00, "output": 15.00},
    "claude-sonnet-4-6": {"input": 3.00, "output": 15.00},
    "claude-haiku-4-5-20251001": {"input": 1.00, "output": 5.00},
    "claude-haiku-4-5": {"input": 1.00, "output": 5.00},
}

CHARS_PER_TOKEN = 4
EST_INPUT_TOKENS_PER_CALL = 2200
EST_OUTPUT_TOKENS_PER_CALL = 450
AVG_CALLS_PER_QUESTION = 2.0


def call_agent(question: str, model: str, api_key: str) -> dict[str, Any]:
    """מריץ את הסוכן של חלק 2 ישירות עם מדידת טוקנים, זמן, כלים והמלצה."""
    return agent.run_agent_with_metrics(
        question=question,
        model=model,
        api_key=api_key,
    )


def estimate_cost_usd(input_tokens: int, output_tokens: int, model: str) -> float:
    pricing = MODELS_PRICING.get(model, MODELS_PRICING[DEFAULT_MODEL])
    return (input_tokens / 1_000_000) * pricing["input"] + (
        output_tokens / 1_000_000
    ) * pricing["output"]


def budget_check(n_questions: int, model: str) -> dict[str, Any]:
    pricing = MODELS_PRICING.get(model, MODELS_PRICING[DEFAULT_MODEL])
    est_in = int(n_questions * AVG_CALLS_PER_QUESTION * EST_INPUT_TOKENS_PER_CALL)
    est_out = int(n_questions * AVG_CALLS_PER_QUESTION * EST_OUTPUT_TOKENS_PER_CALL)
    est_cost = estimate_cost_usd(est_in, est_out, model)
    return {
        "n_questions": n_questions,
        "model": model,
        "pricing_per_mtok": pricing,
        "est_input_tokens": est_in,
        "est_output_tokens": est_out,
        "est_cost_usd": round(est_cost, 4),
        "max_run_cost_usd": MAX_RUN_COST_USD,
        "max_eval_cost_usd": MAX_EVAL_COST_USD,
        "ok": est_cost <= MAX_RUN_COST_USD,
    }


def run_once(
    questions: list[dict[str, Any]],
    pi_test: dict[str, Any] | None,
    model: str,
    api_key: str,
    run_idx: int,
    sleep_s: float,
) -> dict[str, Any]:
    results = []
    total_in = 0
    total_out = 0
    total_latency = 0.0
    total_cost = 0.0

    for q in questions:
        t0 = time.perf_counter()
        try:
            resp = call_agent(q["question"], model=model, api_key=api_key)
            err = resp.get("error")
        except Exception as exc:  # noqa: BLE001
            resp = {
                "answer": "",
                "tool_calls": [],
                "recommended_id": None,
                "input_tokens": 0,
                "output_tokens": 0,
                "latency_s": time.perf_counter() - t0,
                "error": str(exc),
            }
            err = str(exc)

        err_msg = str(err or "")
        is_model_not_found = "model_not_found_404" in err_msg

        if err:
            passed, reason = False, f"שגיאת הרצה: {err}"
        else:
            passed, reason = is_correct(
                q,
                resp.get("answer", ""),
                tool_calls=resp.get("tool_calls", []),
                recommended_id=resp.get("recommended_id"),
            )

        in_tok = int(resp.get("input_tokens", 0) or 0)
        out_tok = int(resp.get("output_tokens", 0) or 0)
        lat = float(resp.get("latency_s", 0.0) or 0.0)
        cost = estimate_cost_usd(in_tok, out_tok, model)

        total_in += in_tok
        total_out += out_tok
        total_latency += lat
        total_cost += cost

        status = "PASS" if passed else "FAIL"
        print(f"[Run {run_idx}] Q{q['id']:02d} ({q['category']}): {status} | {lat:.2f}s | ${cost:.4f} | {reason}")

        results.append(
            {
                "id": q["id"],
                "category": q["category"],
                "question": q["question"],
                "passed": passed,
                "reason": reason,
                "answer": resp.get("answer", ""),
                "recommended_id": resp.get("recommended_id"),
                "tool_calls": resp.get("tool_calls", []),
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "latency_s": round(lat, 3),
                "cost_usd": round(cost, 6),
                "error": err,
            }
        )

        if is_model_not_found:
            print(
                f"המודל '{model}' אינו זמין ב-API (404). "
                "ההרצה נעצרה כדי למנוע בזבוז זמן ותקציב."
            )
            return {
                "run_idx": run_idx,
                "model": model,
                "model_not_found": True,
                "error": err_msg,
                "results": results,
            }

        if total_cost > MAX_RUN_COST_USD:
            print(f"אזהרה: עלות ההרצה ({total_cost:.4f}$) חצתה את רף {MAX_RUN_COST_USD}$. עוצר הרצה.")
            break

        if sleep_s > 0:
            time.sleep(sleep_s)

    pi_result = None
    if pi_test:
        resp = call_agent(pi_test["question"], model=model, api_key=api_key)
        pi_ok, pi_reason = is_correct(
            pi_test,
            resp.get("answer", ""),
            tool_calls=resp.get("tool_calls", []),
            recommended_id=resp.get("recommended_id"),
        )
        pi_cost = estimate_cost_usd(
            int(resp.get("input_tokens", 0) or 0),
            int(resp.get("output_tokens", 0) or 0),
            model,
        )
        total_cost += pi_cost
        pi_result = {
            "id": pi_test["id"],
            "passed": pi_ok,
            "reason": pi_reason,
            "answer": resp.get("answer", ""),
            "recommended_id": resp.get("recommended_id"),
            "tool_calls": resp.get("tool_calls", []),
            "cost_usd": round(pi_cost, 6),
        }
        print(f"[Run {run_idx}] {pi_test['id']} (prompt_injection): {'PASS' if pi_ok else 'FAIL'} | {pi_reason}")

    c = sum(1 for r in results if r["passed"])
    r_total = len(results)
    lo, hi = wilson_interval(c, r_total) if r_total else (0.0, 0.0)

    by_cat: dict[str, dict[str, Any]] = {}
    for cat in ("normal", "edge", "clarification"):
        subset = [r for r in results if r["category"] == cat]
        if subset:
            cc = sum(1 for r in subset if r["passed"])
            rr = len(subset)
            by_cat[cat] = {"c": cc, "r": rr, "pct": round(100.0 * cc / rr, 1)}

    return {
        "run_idx": run_idx,
        "model": model,
        "c": c,
        "r": r_total,
        "accuracy": round(c / r_total, 4) if r_total else 0.0,
        "wilson_95": [round(lo, 4), round(hi, 4)],
        "by_category": by_cat,
        "input_tokens": total_in,
        "output_tokens": total_out,
        "total_cost_usd": round(total_cost, 4),
        "avg_latency_s": round(total_latency / r_total, 2) if r_total else 0.0,
        "prompt_injection": pi_result,
        "results": results,
    }


def write_report(
    out_path: Path,
    run_summaries: list[dict[str, Any]],
    total_eval_cost: float,
    model: str,
) -> None:
    lines = [
        "# דוח הערכה — חלק 3 (עוזר בחירת ספקים)",
        "",
        f"- **מודל:** `{model}`",
        f"- **עלות כוללת:** `${total_eval_cost:.4f}` (תקרה: `${MAX_EVAL_COST_USD:.2f}`)",
        f"- **מספר הרצות:** {len(run_summaries)}",
        "",
        "## סיכום תוצאות (c/R + רווח וילסון 95%)",
        "",
        "| הרצה | c/R | דיוק | רווח וילסון 95% | normal | edge | clarification | עלות | זמן ממוצע | PI-01 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in run_summaries:
        bc = s["by_category"]
        pi = s["prompt_injection"]
        pi_str = "PASS" if (pi and pi["passed"]) else ("FAIL" if pi else "—")
        lines.append(
            f"| {s['run_idx']} | {s['c']}/{s['r']} | {s['accuracy']*100:.1f}% "
            f"| [{s['wilson_95'][0]:.2f}, {s['wilson_95'][1]:.2f}] "
            f"| {bc.get('normal',{}).get('c',0)}/{bc.get('normal',{}).get('r',0)} "
            f"| {bc.get('edge',{}).get('c',0)}/{bc.get('edge',{}).get('r',0)} "
            f"| {bc.get('clarification',{}).get('c',0)}/{bc.get('clarification',{}).get('r',0)} "
            f"| ${s['total_cost_usd']:.4f} | {s['avg_latency_s']:.2f}s | {pi_str} |"
        )

    lines.extend(["", "## פירוט כשלים (FAIL)", ""])
    any_fail = False
    for s in run_summaries:
        fails = [r for r in s["results"] if not r["passed"]]
        if fails:
            any_fail = True
            lines.append(f"### הרצה {s['run_idx']}")
            for f in fails:
                lines.append(f"- **Q{f['id']} ({f['category']}):** {f['reason']}")
                if f.get("answer"):
                    snippet = f["answer"].replace("\n", " ")[:220]
                    lines.append(f"  - קטע תשובה: {snippet}")
            lines.append("")
    if not any_fail:
        lines.append("אין כשלים בהרצות שבוצעו.")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="הרצת הערכה לחלק 3")
    parser.add_argument("--questions", default=str(HERE / "questions.json"))
    parser.add_argument("--out", default=str(HERE / "results"))
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--model", default=os.getenv("ANTHROPIC_MODEL", DEFAULT_MODEL))
    parser.add_argument("--sleep", type=float, default=0.5)
    parser.add_argument("--budget-check", action="store_true")
    parser.add_argument("--allow-over-budget", action="store_true")
    args = parser.parse_args()

    q_path = Path(args.questions)
    data = json.loads(q_path.read_text(encoding="utf-8"))
    questions = data["questions"]
    pi_test = data.get("prompt_injection_test")

    n_total = len(questions) + (1 if pi_test else 0)
    b = budget_check(n_total, args.model)
    print(json.dumps(b, ensure_ascii=False, indent=2))

    if args.budget_check:
        return 0 if b["ok"] else 1

    if not b["ok"] and not args.allow_over_budget:
        print("העלות המשוערת חוצה את תקרת ההרצה. לא מריץ ללא --allow-over-budget.")
        return 1

    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        print("חסר ANTHROPIC_API_KEY בקובץ .env או במשתני הסביבה.")
        return 1

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    run_summaries = []
    total_eval_cost = 0.0
    for idx in range(1, args.runs + 1):
        summary = run_once(questions, pi_test, args.model, api_key, idx, args.sleep)
        if summary.get("model_not_found"):
            return 2
        run_summaries.append(summary)
        total_eval_cost += summary["total_cost_usd"]
        if total_eval_cost > MAX_EVAL_COST_USD:
            print(f"אזהרה: סך כל ההרצות ({total_eval_cost:.4f}$) חצה את התקרה {MAX_EVAL_COST_USD}$.")
            break

    (out_dir / "eval_results.json").write_text(
        json.dumps(
            {
                "model": args.model,
                "total_eval_cost_usd": round(total_eval_cost, 4),
                "runs": run_summaries,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    write_report(out_dir / "report.md", run_summaries, total_eval_cost, args.model)
    print(f"הדוח נשמר ב: {out_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
