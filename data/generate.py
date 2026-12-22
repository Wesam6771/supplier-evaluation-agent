"""Génère les données synthétiques du projet 8 (seed fixe, reproductible).

Cas introduits volontairement, comme demandé dans les consignes :
- un fournisseur pas cher mais mauvais en délais (SUP-02)
- un fournisseur avec seulement 3 livraisons (SUP-09, peu de données)
- une offre expirée (SUP-05 sur P-200)
- une offre avec MOQ supérieur à la quantité demandée (SUP-06 sur P-200)
- une offre trop lente pour la date demandée (SUP-07 sur P-200)
- un article sans aucune offre valable (P-999)
"""
import csv
import os
import random
from datetime import date, timedelta

random.seed(42)
HERE = os.path.dirname(os.path.abspath(__file__))
REF = date(2026, 12, 22)

SUPPLIERS = [
    # id, nom, pays, fiabilité délais, taux de défauts, nb livraisons
    ("SUP-01", "Alpha Components", "ישראל", 0.96, 0.001, 42),
    ("SUP-02", "Beta CheapParts", "סין", 0.62, 0.012, 38),   # pas cher, mauvais délais
    ("SUP-03", "Gamma Industrial", "גרמניה", 0.93, 0.0005, 35),
    ("SUP-04", "Delta Supply", "טורקיה", 0.85, 0.004, 30),
    ("SUP-05", "Epsilon Trade", "פולין", 0.88, 0.003, 27),
    ("SUP-06", "Zeta Bulk", "הודו", 0.90, 0.002, 24),
    ("SUP-07", "Eta Logistics", "יוון", 0.80, 0.006, 21),
    ("SUP-08", "Theta Parts", "ישראל", 0.98, 0.0002, 18),
    ("SUP-09", "Iota Newcomer", "צ'כיה", 1.00, 0.000, 3),    # peu de données
    ("SUP-10", "Kappa Global", "ארה\"ב", 0.91, 0.0015, 33),
]

# item, fournisseur, prix, moq, délai jours, validité
QUOTES = [
    ("P-200", "SUP-01", 12.40, 100, 14, "2027-03-31"),
    ("P-200", "SUP-02", 8.90, 200, 21, "2027-02-28"),   # le moins cher
    ("P-200", "SUP-03", 13.10, 50, 10, "2027-04-30"),
    ("P-200", "SUP-04", 10.75, 100, 18, "2027-01-31"),
    ("P-200", "SUP-05", 9.60, 100, 12, "2026-11-30"),   # expirée
    ("P-200", "SUP-06", 9.20, 1000, 16, "2027-03-31"),  # MOQ trop grand pour 500
    ("P-200", "SUP-07", 11.30, 100, 75, "2027-03-31"),  # trop lent pour le 1.3
    ("P-200", "SUP-08", 14.00, 50, 7, "2027-05-31"),
    ("P-200", "SUP-09", 10.10, 100, 15, "2027-02-15"),  # 3 livraisons seulement
    ("P-200", "SUP-10", 12.90, 250, 20, "2027-03-15"),
    ("P-310", "SUP-01", 4.20, 500, 10, "2027-03-31"),
    ("P-310", "SUP-02", 3.10, 500, 25, "2027-02-28"),
    ("P-310", "SUP-04", 3.80, 250, 14, "2027-01-31"),
    ("P-310", "SUP-08", 4.90, 100, 5, "2027-05-31"),
    ("P-999", "SUP-02", 99.00, 10, 90, "2026-10-31"),   # expirée, aucune valable
]


def main():
    with open(os.path.join(HERE, "suppliers.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["supplier_id", "name", "country"])
        for sid, name, country, *_ in SUPPLIERS:
            w.writerow([sid, name, country])

    with open(os.path.join(HERE, "quotes.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["supplier_id", "item", "unit_price", "moq",
                    "lead_time_days", "valid_until"])
        for item, sid, price, moq, lead, valid in QUOTES:
            w.writerow([sid, item, price, moq, lead, valid])

    with open(os.path.join(HERE, "deliveries.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["supplier_id", "po_id", "item", "promised_date",
                    "delivered_date", "qty", "defective_qty"])
        po = 1000
        for sid, _name, _country, reliability, defect_rate, count in SUPPLIERS:
            for _ in range(count):
                po += 1
                promised = REF - timedelta(days=random.randint(5, 350))
                if random.random() < reliability:
                    delivered = promised - timedelta(days=random.randint(0, 3))
                else:
                    delivered = promised + timedelta(days=random.randint(1, 12))
                qty = random.choice([100, 200, 250, 500, 1000])
                defective = sum(1 for _ in range(qty) if random.random() < defect_rate)
                w.writerow([sid, f"PO-{po}", random.choice(["P-200", "P-310"]),
                            promised, delivered, qty, defective])
    print("Données générées dans", HERE)


if __name__ == "__main__":
    main()
