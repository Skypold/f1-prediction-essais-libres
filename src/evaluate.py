"""Étape 4 : précision GP par GP, modèle vs baseline.

Sorties : output/metrics.csv (une ligne par GP x cible x méthode), résumé à l'écran.
Cibles : Q (qualif), R_fp (course depuis les FP seules), R_q (course, grille réelle connue).
Course : les non-classés sont exclus du Spearman et de la MAE (comptés dans n_dnf).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"

TARGETS = {  # cible -> (colonne réelle, baseline, modèle)
    "Q": ("q_pos", "base_q", "model_q"),
    "R_fp": ("r_pos", "base_r_fp", "model_r_fp"),
    "R_q": ("r_pos", "base_r_q", "model_r_q"),
}


def score(g, real, pred, race):
    g = g.dropna(subset=[real, pred])
    if race:
        g = g[g["r_class"].astype(str).str.isnumeric()]
    if len(g) < 5:
        return {}
    p = g[pred].rank(method="first")
    r = g[real].rank(method="first")
    top = lambda k: len(set(g.loc[p <= k, "Driver"]) & set(g.loc[r <= k, "Driver"]))
    return dict(spearman=np.corrcoef(p, r)[0, 1], mae=(p - r).abs().mean(),
                first_ok=int(g.loc[p == 1, "Driver"].iloc[0] == g.loc[r == 1, "Driver"].iloc[0]),
                top3=top(3), top10=top(10), n=len(g))


def main():
    pr = pd.read_csv(OUT / "predictions.csv")
    evs = pd.read_csv(ROOT / "data" / "events.csv").set_index("round")
    rows = []
    for rnd, g in pr.groupby("round"):
        for tgt, (real, base, model) in TARGETS.items():
            race = tgt != "Q"
            n_dnf = int((~g["r_class"].astype(str).str.isnumeric()).sum()) if race else 0
            for meth, col in (("baseline", base), ("modele", model)):
                s = score(g, real, col, race)
                if s:
                    rows.append(dict(round=rnd, event=evs.loc[rnd, "event"], sprint=evs.loc[rnd, "sprint"],
                                     target=tgt, method=meth, n_dnf=n_dnf, **s))
    m = pd.DataFrame(rows)
    m.to_csv(OUT / "metrics.csv", index=False)

    agg = (m.groupby(["target", "method"])[["spearman", "mae", "first_ok", "top3", "top10"]]
           .mean().round(2).unstack("method"))
    print("Moyenne saison (pole/vainqueur = taux de réussite ; top3/top10 = pilotes justes en moyenne)")
    print(agg.to_string())
    print("\nWeek-ends sprint vs classiques (MAE) :")
    print(m.pivot_table(index=["target", "method"], columns="sprint", values="mae").round(2).to_string())


if __name__ == "__main__":
    main()
