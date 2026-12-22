from __future__ import annotations

import json
import os
from typing import Any

from google import genai
from google.genai import types

from tools import DEFAULT_WEIGHTS, get_quotes, get_supplier_kpis, rank_suppliers

SYSTEM_PROMPT = """אתה סוכן עזר לקניין/ית להערכת ספקים ובחירת ספק להזמנה (פרויקט 8).
כללים מחייבים:
1. אל תחשב ציונים, דירוגים, ממוצעים או רווחי וילסון בעצמך — השתמש תמיד בכלים.
2. סנן והסבר כל ספק שנפסל (תוקף, MOQ, זמן אספקה/תאריך יעד).
3. ציין הסתייגות ברורה אם לספק יש מעט אספקות (למשל low_data_warning או פחות מ-5 אספקות).
4. אם אין הצעות תקפות או שהשאלה חסרה/לא קשורה לנתונים — אמור זאת בבירור ואל תמציא עובדות.
5. הצג המלצה ברורה בהתאם לדירוג הכלי ולמשקלים שנבחרו.
"""

DEFAULT_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]


def _build_tools_schema() -> list[types.Tool]:
    return [
        types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name="get_supplier_kpis",
                    description="מחזיר מדדי אספקות בזמן (כולל רווח וילסון 95%), PPM פגומים ומספר אספקות לספק.",
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "supplier_id": types.Schema(type=types.Type.STRING, description="מזהה ספק, למשל SUP-01"),
                            "months": types.Schema(type=types.Type.INTEGER, description="מספר חודשים אחורה, ברירת מחדל 12"),
                        },
                        required=["supplier_id"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="get_quotes",
                    description="מחזיר הצעות מחיר לפריט: תקפות ופסולות (תוקף, MOQ, תאריך יעד).",
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "item": types.Schema(type=types.Type.STRING, description="קוד פריט, למשל P-200"),
                            "qty": types.Schema(type=types.Type.INTEGER, description="כמות נדרשת"),
                            "need_by": types.Schema(type=types.Type.STRING, description="תאריך יעד בפורמט YYYY-MM-DD"),
                        },
                        required=["item", "qty", "need_by"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="rank_suppliers",
                    description="מסנן ספקים לפי דרישות חובה ומדרג לפי ציון משוקלל S = sum(w_j * s_ij).",
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "item": types.Schema(type=types.Type.STRING, description="קוד פריט"),
                            "qty": types.Schema(type=types.Type.INTEGER, description="כמות נדרשת"),
                            "need_by": types.Schema(type=types.Type.STRING, description="תאריך יעד בפורמט YYYY-MM-DD"),
                            "weights": types.Schema(
                                type=types.Type.OBJECT,
                                description="משקלים שסכומם 1: price, on_time, quality, lead_time",
                                properties={
                                    "price": types.Schema(type=types.Type.NUMBER),
                                    "on_time": types.Schema(type=types.Type.NUMBER),
                                    "quality": types.Schema(type=types.Type.NUMBER),
                                    "lead_time": types.Schema(type=types.Type.NUMBER),
                                },
                            ),
                        },
                        required=["item", "qty", "need_by"],
                    ),
                ),
            ]
        )
    ]


def _execute_tool(name: str, args: dict[str, Any], weights: dict[str, float]) -> dict[str, Any]:
    if name == "get_supplier_kpis":
        return get_supplier_kpis(
            supplier_id=args.get("supplier_id", ""),
            months=args.get("months", 12),
        )
    if name == "get_quotes":
        return get_quotes(
            item=args.get("item", ""),
            qty=args.get("qty", 0),
            need_by=args.get("need_by", ""),
        )
    if name == "rank_suppliers":
        tool_weights = args.get("weights") or weights or DEFAULT_WEIGHTS
        return rank_suppliers(
            item=args.get("item", ""),
            qty=args.get("qty", 0),
            need_by=args.get("need_by", ""),
            weights=tool_weights,
        )
    return {"error": f"כלי לא מוכר: {name}", "expected": "get_supplier_kpis | get_quotes | rank_suppliers"}


def run_agent(
    messages: list[dict[str, str]],
    model_name: str,
    weights: dict[str, float],
    max_steps: int = 6,
) -> tuple[str, list[dict[str, Any]], dict[str, Any] | None]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return (
            "חסר מפתח GEMINI_API_KEY. הגדר אותו ב-.env (מקומית) או ב-Secrets של האפליקציה.",
            [],
            None,
        )

    client = genai.Client(api_key=api_key)
    contents: list[types.Content] = []
    for m in messages:
        role = "user" if m["role"] == "user" else "model"
        contents.append(types.Content(role=role, parts=[types.Part.from_text(text=m["content"])]))

    config = types.GenerateContentConfig(
        system_instruction=f"{SYSTEM_PROMPT}\nמשקלים פעילים כעת: {json.dumps(weights, ensure_ascii=False)}",
        tools=_build_tools_schema(),
        temperature=0.2,
    )

    traces: list[dict[str, Any]] = []
    latest_ranking: dict[str, Any] | None = None

    try:
        for _ in range(max_steps):
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )

            candidate = response.candidates[0] if response.candidates else None
            if not candidate or not candidate.content:
                return "לא התקבלה תשובה מהמודל.", traces, latest_ranking

            contents.append(candidate.content)
            function_calls = [
                part.function_call
                for part in candidate.content.parts
                if getattr(part, "function_call", None) is not None
            ]

            if not function_calls:
                text_parts = [
                    part.text
                    for part in candidate.content.parts
                    if getattr(part, "text", None)
                ]
                final_text = "\n".join(text_parts).strip() or "הסוכן סיים ללא טקסט."
                return final_text, traces, latest_ranking

            response_parts: list[types.Part] = []
            for fc in function_calls:
                tool_name = fc.name
                tool_args = dict(fc.args or {})
                result = _execute_tool(tool_name, tool_args, weights)
                traces.append({"tool": tool_name, "args": tool_args, "output": result})
                if tool_name == "rank_suppliers" and "ranking" in result:
                    latest_ranking = result

                response_parts.append(
                    types.Part.from_function_response(name=tool_name, response={"result": result})
                )

            contents.append(types.Content(role="user", parts=response_parts))

        return "הסוכן הגיע למגבלת הצעדים לפני סיום התשובה.", traces, latest_ranking

    except Exception as exc:
        err = str(exc)
        if "429" in err or "RESOURCE_EXHAUSTED" in err or "quota" in err.lower():
            return (
                "הגענו למגבלת קצב/מכסה ב-Google AI Studio (שגיאה 429). נסה שוב בעוד רגע או החלף מודל בסרגל הצד.",
                traces,
                latest_ranking,
            )
        return (
            "אירעה שגיאה בהפעלת הסוכן. נסה שוב או בדוק את הגדרות המודל והמפתח.",
            traces,
            latest_ranking,
        )
