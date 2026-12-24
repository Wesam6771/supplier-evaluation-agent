"""Partie 1 - Données et outils : évaluation de fournisseurs (projet 8).

Trois outils déterministes, appelables par l'agent (partie 2) :
- get_supplier_kpis(supplier_id, months=12)
- get_quotes(item, qty, need_by)
- rank_suppliers(item, qty, need_by, weights)

Chaque outil renvoie un dict JSON-sérialisable. En cas d'erreur, il renvoie
{"error": "...", "expected": "..."} au lieu de lever une exception.
Tous les calculs sont faits ici, dans le code, jamais par le modèle.
"""
from __future__ import annotations

import csv
import math
import os
from datetime import date, timedelta

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
REFERENCE_DATE = date(2026, 12, 22)  # "aujourd'hui" du scénario
DEFAULT_WEIGHTS = {"price": 0.40, "on_time": 0.30, "quality": 0.20, "lead_time": 0.10}


def _load(name):
    with open(os.path.join(DATA_DIR, name), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _suppliers():
    return {r["supplier_id"]: r for r in _load("suppliers.csv")}


def _parse_date(value, field):
    try:
        return date.fromisoformat(str(value))
    except (ValueError, TypeError):
        return None


def _error(message, expected):
    return {"error": message, "expected": expected}


def wilson_interval(successes, total, z=1.96):
    """Intervalle de Wilson à 95 % pour une proportion."""
    if total == 0:
        return [0.0, 1.0]
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return [round(max(0.0, centre - margin), 4), round(min(1.0, centre + margin), 4)]


def get_supplier_kpis(supplier_id, months=12):
    """Indicateurs d'un fournisseur sur les derniers mois : livraisons à
    temps (avec intervalle de Wilson), défauts en PPM, nombre de livraisons."""
    suppliers = _suppliers()
    if supplier_id not in suppliers:
        return _error(f"Fournisseur inconnu : {supplier_id}",
                      "supplier_id existant, ex. 'SUP-01'")
    try:
        months = int(months)
    except (TypeError, ValueError):
        return _error("months doit être un entier", "months, ex. 12")
    since = REFERENCE_DATE - timedelta(days=30 * months)
    rows = [r for r in _load("deliveries.csv")
            if r["supplier_id"] == supplier_id
            and _parse_date(r["delivered_date"], "delivered_date") >= since]
    total = len(rows)
    on_time = sum(1 for r in rows
                  if _parse_date(r["delivered_date"], "d") <= _parse_date(r["promised_date"], "p"))
    qty = sum(int(r["qty"]) for r in rows)
    defective = sum(int(r["defective_qty"]) for r in rows)
    return {
        "supplier_id": supplier_id,
        "name": suppliers[supplier_id]["name"],
        "country": suppliers[supplier_id]["country"],
        "months": months,
        "deliveries": total,
        "on_time": on_time,
        "on_time_rate": round(on_time / total, 4) if total else None,
        "on_time_wilson_95": wilson_interval(on_time, total),
        "units_received": qty,
        "defective_units": defective,
        "defect_ppm": round(defective / qty * 1_000_000) if qty else None,
        "low_data_warning": total < 5,
    }


def _quote_status(quote, qty, need_by):
    """None si l'offre est valable, sinon la raison du rejet."""
    if _parse_date(quote["valid_until"], "v") < REFERENCE_DATE:
        return f"הצעה פגה ב-{quote['valid_until']}"
    if int(quote["moq"]) > qty:
        return f"MOQ {quote['moq']} גדול מהכמות המבוקשת {qty}"
    arrival = REFERENCE_DATE + timedelta(days=int(quote["lead_time_days"]))
    if arrival > need_by:
        return f"זמן אספקה {quote['lead_time_days']} ימים, מגיע {arrival} אחרי {need_by}"
    return None


def get_quotes(item, qty, need_by):
    """Offres pour un article : valables d'abord, rejetées avec la raison.
    Filtres obligatoires : validité, MOQ, délai d'arrivée avant need_by."""
    need = _parse_date(need_by, "need_by")
    if need is None:
        return _error(f"Date invalide : {need_by}", "need_by au format AAAA-MM-JJ")
    try:
        qty = int(qty)
    except (TypeError, ValueError):
        return _error("qty doit être un entier", "qty, ex. 500")
    suppliers = _suppliers()
    valid, rejected = [], []
    for q in _load("quotes.csv"):
        if q["item"] != item:
            continue
        entry = {
            "supplier_id": q["supplier_id"],
            "name": suppliers[q["supplier_id"]]["name"],
            "item": item,
            "unit_price": float(q["unit_price"]),
            "moq": int(q["moq"]),
            "lead_time_days": int(q["lead_time_days"]),
            "valid_until": q["valid_until"],
        }
        reason = _quote_status(q, qty, need)
        if reason is None:
            valid.append(entry)
        else:
            entry["rejection_reason"] = reason
            rejected.append(entry)
    if not valid and not rejected:
        return _error(f"Aucune offre pour l'article {item}",
                      "item existant, ex. 'P-200'")
    return {"item": item, "qty": qty, "need_by": str(need),
            "valid_quotes": sorted(valid, key=lambda e: e["unit_price"]),
            "rejected_quotes": rejected}


def _normalise(values, lower_is_better):
    lo, hi = min(values), max(values)
    if hi == lo:
        return [1.0] * len(values)
    if lower_is_better:
        return [(hi - v) / (hi - lo) for v in values]
    return [(v - lo) / (hi - lo) for v in values]


def rank_suppliers(item, qty, need_by, weights=None):
    """Classement des fournisseurs valables par note pondérée
    S = somme(w_j * s_ij), poids par défaut 40/30/20/10.
    Le premier du classement est le fournisseur recommandé."""
    weights = weights or DEFAULT_WEIGHTS
    if set(weights) != set(DEFAULT_WEIGHTS) or abs(sum(weights.values()) - 1) > 1e-6:
        return _error("Les poids doivent couvrir price, on_time, quality, "
                      "lead_time et sommer à 1",
                      "weights={'price':0.4,'on_time':0.3,'quality':0.2,'lead_time':0.1}")
    quotes = get_quotes(item, qty, need_by)
    if "error" in quotes:
        return quotes
    valid = quotes["valid_quotes"]
    if not valid:
        return {"item": item, "qty": qty, "need_by": need_by, "ranking": [],
                "rejected_quotes": quotes["rejected_quotes"],
                "message": "אין הצעה תקפה אחת, אי אפשר להמליץ"}
    rows = []
    for q in valid:
        kpis = get_supplier_kpis(q["supplier_id"])
        rows.append({**q, "on_time_rate": kpis["on_time_rate"] or 0.0,
                     "on_time_wilson_95": kpis["on_time_wilson_95"],
                     "deliveries": kpis["deliveries"],
                     "defect_ppm": kpis["defect_ppm"] or 0,
                     "low_data_warning": kpis["low_data_warning"]})
    # Pour les délais, on note la borne basse de l'intervalle de Wilson,
    # pas le taux brut : un fournisseur avec 3 livraisons parfaites ne doit
    # pas passer devant un fournisseur éprouvé (consignes, projet 8).
    scores = {
        "price": _normalise([r["unit_price"] for r in rows], True),
        "on_time": _normalise([r["on_time_wilson_95"][0] for r in rows], False),
        "quality": _normalise([r["defect_ppm"] for r in rows], True),
        "lead_time": _normalise([r["lead_time_days"] for r in rows], True),
    }
    for i, r in enumerate(rows):
        r["scores"] = {k: round(scores[k][i], 4) for k in scores}
        r["total_score"] = round(sum(weights[k] * scores[k][i] for k in scores), 4)
    ranking = sorted(rows, key=lambda r: -r["total_score"])
    return {"item": item, "qty": qty, "need_by": need_by, "weights": weights,
            "ranking": ranking, "rejected_quotes": quotes["rejected_quotes"],
            "recommended_supplier_id": ranking[0]["supplier_id"]}
