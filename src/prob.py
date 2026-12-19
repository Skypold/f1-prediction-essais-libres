"""Étape 6 : couche probabiliste (abandons, SC) par Monte Carlo, en walk-forward strict.

Pour le GP n, à partir des GP 1..n-1 uniquement :
  P(abandon) par écurie : taux d'abandon de l'écurie, rétréci vers le taux saison (K_SHRINK).
  P(SC ou drapeau rouge) : fréquence passée avec lissage de Laplace.
  Dispersion : écart-type des erreurs de rang passées du modèle, séparé course avec / sans SC.
On tire N_SIM courses : rang du modèle + bruit gaussien, abandons tirés au sort.
Version naïve à battre : rang de la baseline, une seule dispersion, même taux d'abandon pour tous, pas de SC.

Sorties : output/probas.csv, output/prob_metrics.csv, output/sc.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "output"

# --- Hypothèses (voir docs/hypotheses.md) ---
N_SIM = 5000
K_SHRINK = 8          # départs fictifs au taux saison ajoutés à chaque écurie (supposé)
PRIOR_DNF = 0.08      # taux d'abandon avant toute course (supposé)
PRIOR_SIGMA = 3.0     # dispersion en positions avant historique suffisant (supposé)
MIN_RACES_SIGMA = 3   # courses minimum pour estimer une dispersion
SEED = 2026
N_SIM_FIT = 1000      # tirages par essai lors du calage de la dispersion
MULTS = (0.4, 0.55, 0.7, 0.85, 1.0, 1.2)  # multiplicateurs de dispersion testés (calés walk-forward)

MODES = {"R_q": ("model_r_q", "base_r_q"), "R_fp": ("model_r_fp", "base_r_fp")}


def finished(c):
    return c.astype(str).str.fullmatch(r"\d+")


def residual_sigma(past, col, mask=None):
    """Écart-type de l'erreur de rang, parmi les pilotes classés, sur les GP passés."""
    e = []
    for rnd, g in past.groupby("round"):
        if mask is not None and not mask.get(rnd, False):
            continue
        g = g[finished(g["r_class"])].dropna(subset=[col, "r_pos"])
        e.extend((g[col].rank(method="first") - g["r_pos"].rank(method="first")).tolist())
    n = past["round"].nunique() if mask is None else sum(mask.get(r, False) for r in past["round"].unique())
    return float(np.std(e)) if n >= MIN_RACES_SIGMA and len(e) > 5 else None


def scale(c, k):
    """Multiplie les deux dispersions d'une entrée de simulation par k."""
    return c[0], c[1], c[2], c[3] * k, c[4] * k


def calib_mult(hist, rng):
    """Multiplicateur de dispersion qui minimise le Brier (victoire + podium + points) sur les GP passés."""
    if len(hist) < MIN_RACES_SIGMA:
        return 1.0
    best, best_e = 1.0, np.inf
    for k in MULTS:
        e = 0.0
        for c, y in hist:
            p = simulate(*scale(c, k), rng, n=N_SIM_FIT)
            e += sum(brier(p[i], y[t]) for i, t in enumerate(("win", "podium", "points")))
        if e < best_e:
            best, best_e = k, e
    return best


def simulate(center, p_dnf, p_sc, sig_sc, sig_clean, rng, n=None):
    n = n or N_SIM
    d = len(center)
    sc = rng.random(n) < p_sc
    sig = np.where(sc, sig_sc, sig_clean)[:, None]
    score = center[None, :] + rng.normal(0, 1, (n, d)) * sig
    score += (rng.random((n, d)) < p_dnf[None, :]) * 1000  # abandon -> fond de classement
    pos = score.argsort(axis=1).argsort(axis=1) + 1
    return (pos == 1).mean(0), (pos <= 3).mean(0), (pos <= 10).mean(0)


def brier(p, y):
    return float(np.sum((p - y) ** 2))


def main():
    pr = pd.read_csv(OUT / "predictions.csv")
    res = pd.read_csv(DATA / "results.csv")
    race = res.groupby("round")[["had_sc", "had_red", "had_vsc"]].first()
    race["incident"] = race["had_sc"] | race["had_red"]
    rng = np.random.default_rng(SEED)
    probs, mets, scs, mults = [], [], [], []
    cache = {(m, k): [] for m in MODES for k in ("m", "b")}  # entrées des GP passés, pour caler la dispersion

    for rnd in sorted(pr["round"].unique()):
        g = pr[pr["round"] == rnd].dropna(subset=["r_pos"]).reset_index(drop=True)
        past = pr[pr["round"] < rnd]
        past_inc = race.loc[race.index < rnd, "incident"]
        n_past = len(past_inc)

        # Abandons : écurie rétrécie vers la saison
        if n_past:
            dnf = ~finished(past["r_class"])
            p_season = (dnf.sum() + 1) / (len(past) + 1 / PRIOR_DNF)
            team = dnf.groupby(past["Team"]).agg(["sum", "size"])
            rate = (team["sum"] + K_SHRINK * p_season) / (team["size"] + K_SHRINK)
            p_dnf = g["Team"].map(rate).fillna(p_season).to_numpy()
        else:
            p_season, p_dnf = PRIOR_DNF, np.full(len(g), PRIOR_DNF)
        p_sc = (past_inc.sum() + 1) / (n_past + 2)
        scs.append(dict(round=rnd, p_incident=p_sc, incident=bool(race.loc[rnd, "incident"]),
                        had_sc=bool(race.loc[rnd, "had_sc"]), had_vsc=bool(race.loc[rnd, "had_vsc"]),
                        had_red=bool(race.loc[rnd, "had_red"])))

        y_dnf = (~finished(g["r_class"])).to_numpy().astype(float)
        y = {"win": (g["r_pos"] == 1).to_numpy(float), "podium": (g["r_pos"] <= 3).to_numpy(float),
             "points": (g["r_pos"] <= 10).to_numpy(float)}
        mets.append(dict(round=rnd, mode="-", target="dnf", modele=brier(p_dnf, y_dnf),
                         naif=brier(np.full(len(g), p_season), y_dnf)))

        for mode, (mcol, bcol) in MODES.items():
            inc = past_inc.to_dict()
            s_all = residual_sigma(past, mcol) or PRIOR_SIGMA
            s_sc = residual_sigma(past, mcol, inc) or s_all
            s_cl = residual_sigma(past, mcol, {k: not v for k, v in inc.items()}) or s_all
            s_base = residual_sigma(past, bcol) or PRIOR_SIGMA
            cm = (g[mcol].to_numpy(float), p_dnf, p_sc, s_sc, s_cl)
            cb = (g[bcol].to_numpy(float), np.full(len(g), p_season), 0, s_base, s_base)
            km, kb = calib_mult(cache[(mode, "m")], rng), calib_mult(cache[(mode, "b")], rng)
            pm = simulate(*scale(cm, km), rng)
            pb = simulate(*scale(cb, kb), rng)
            cache[(mode, "m")].append((cm, y)); cache[(mode, "b")].append((cb, y))
            mults.append(dict(round=rnd, mode=mode, mult_modele=km, mult_naif=kb))
            for i, k in enumerate(("win", "podium", "points")):
                mets.append(dict(round=rnd, mode=mode, target=k, modele=brier(pm[i], y[k]), naif=brier(pb[i], y[k])))
            probs.append(pd.DataFrame(dict(round=rnd, mode=mode, Driver=g["Driver"], Team=g["Team"],
                                           p_win=pm[0], p_podium=pm[1], p_points=pm[2], p_dnf=p_dnf,
                                           r_pos=g["r_pos"], r_class=g["r_class"],
                                           sigma_sc=s_sc, sigma_clean=s_cl)))

    pd.concat(probs).round(4).to_csv(OUT / "probas.csv", index=False)
    m = pd.DataFrame(mets)
    m.to_csv(OUT / "prob_metrics.csv", index=False)
    sc = pd.DataFrame(scs)
    sc.to_csv(OUT / "sc.csv", index=False)
    pd.DataFrame(mults).to_csv(OUT / "prob_mults.csv", index=False)

    agg = m.groupby(["mode", "target"])[["modele", "naif"]].mean()
    agg["gain_%"] = (1 - agg["modele"] / agg["naif"]) * 100
    print("Score de Brier moyen par GP (plus bas = mieux) :")
    print(agg.round(3).to_string())
    bs = ((sc["p_incident"] - sc["incident"]) ** 2).mean()
    print(f"\nSC ou drapeau rouge : {sc['incident'].mean():.0%} des courses ; Brier P(incident) = {bs:.3f} (0,25 = pile ou face)")


if __name__ == "__main__":
    main()
