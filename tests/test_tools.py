import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import tools


def test_recommandation_p200():
    r = tools.rank_suppliers("P-200", 500, "2027-03-01")
    assert r["recommended_supplier_id"] == "SUP-01"
    assert r["ranking"][0]["supplier_id"] == "SUP-01"


def test_filtres_avant_classement():
    r = tools.rank_suppliers("P-200", 500, "2027-03-01")
    rejected = {q["supplier_id"] for q in r["rejected_quotes"]}
    assert rejected == {"SUP-05", "SUP-06", "SUP-07"}  # expirée, MOQ, trop lente
    ranked = {q["supplier_id"] for q in r["ranking"]}
    assert not (rejected & ranked)


def test_peu_de_donnees_pas_premier():
    r = tools.rank_suppliers("P-200", 500, "2027-03-01")
    assert r["ranking"][0]["supplier_id"] != "SUP-09"
    kpis = tools.get_supplier_kpis("SUP-09")
    assert kpis["deliveries"] == 3 and kpis["low_data_warning"] is True
    assert kpis["on_time_wilson_95"][0] < 0.5


def test_aucune_offre_valable():
    r = tools.rank_suppliers("P-999", 10, "2027-03-01")
    assert r["ranking"] == [] and r["rejected_quotes"]


def test_erreurs_json():
    assert "error" in tools.get_supplier_kpis("SUP-99")
    assert "error" in tools.get_quotes("XXX", 10, "2027-03-01")
    assert "error" in tools.rank_suppliers("P-200", 500, "2027-03-01",
                                           {"price": 0.5, "on_time": 0.5,
                                            "quality": 0.5, "lead_time": 0.5})
