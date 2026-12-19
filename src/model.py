"""Étapes 2 et 3 : baseline naïve et modèle v1, en walk-forward strict.

Pour le GP n, on n'utilise que les FP du GP n et les données complètes des GP 1..n-1.
Les poids du modèle sont choisis par recherche sur une grille, en minimisant l'écart moyen
en positions sur les GP passés uniquement.

Sortie : output/predictions.csv (une ligne par GP x pilote, toutes les prédictions + le réel)
"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "output"

# --- Hypothèses (voir docs/hypotheses.md) ---------------------------------
COMPOUND_OFFSET = {"SOFT": 0.0, "MEDIUM": 0.6, "HARD": 1.1}  # % de temps perdu vs tendre (supposé)
FORM_HALFLIFE = 3        # GP : demi-vie de la forme d'écurie (supposé)
MIN_HISTORY = 3          # GP passés requis avant de caler les poids ; sinon poids par défaut
DEFAULT_WQ = (0.6, 0.1, 0.3)       # (un tour, long run, forme) supposé
DEFAULT_WR = (0.5, 0.2, 0.1, 0.2)  # (grille, long run FP, forme positions, rythme course passé) supposé
LOCK_KS = (0, 1, 2, 3, 4, 5, 6)   # tailles de verrou testées (calées walk-forward)
DEFAULT_LOCK = 3                   # avant calage (supposé)
_STEPS =np.round(np.arange(0, 1.01, 0.1), 1)
GRID = [w for w in itertools.product(_STEPS, repeat=3) if abs(sum(w) - 1) < 1e-9]
GRID_R = [w for w in itertools.product(_STEPS, repeat=4) if abs(sum(w) - 1) < 1e-9]


def load():
    best = pd.read_csv(DATA / "fp_best.csv")
    stints = pd.read_csv(DATA / "fp_stints.csv")
    res = pd.read_csv(DATA / "results.csv")
    evs = pd.read_csv(DATA / "events.csv")
    return best, stints, res, evs


def fp_signals(best, stints, rnd):
    """Signaux mesurés en FP pour un GP, en % d'écart au meilleur."""
    b = best[best["round"] == rnd].copy()
    b["adj"] = b["best_s"] * (1 - b["best_compound"].map(COMPOUND_OFFSET).fillna(0.6) / 100)
    b["gap"] = (b["adj"] / b.groupby("session")["adj"].transform("min") - 1) * 100
    # meilleur rang relatif obtenu sur l'ensemble des FP (le pilote retient sa séance la plus représentative)
    one_lap = b.groupby("Driver")["gap"].min().rename("one_lap")

    s = stints[stints["round"] == rnd].copy()
    if len(s):
        s["gap"] = (s["median_s"] / s.groupby(["session", "compound"])["median_s"].transform("min") - 1) * 100
        long_run = s.groupby("Driver")["gap"].median().rename("long_run")
    else:
        long_run = pd.Series(dtype=float, name="long_run")
    team = b.groupby("Driver")["Team"].first()
    return pd.concat([one_lap, long_run, team], axis=1)


def team_form(res, rnd):
    """Forme d'écurie mesurée sur les GP passés (moyenne pondérée exponentielle)."""
    past = res[res["round"] < rnd].copy()
    if past.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float), pd.Series(dtype=float)
    past["q_best"] = past[["q1_s", "q2_s", "q3_s"]].min(axis=1)
    past["q_gap"] = (past["q_best"] / past.groupby("round")["q_best"].transform("min") - 1) * 100
    w = 0.5 ** ((rnd - 1 - past["round"]) / FORM_HALFLIFE)
    past["w"] = w
    def ew(col):
        p = past.dropna(subset=[col])
        return (p[col] * p["w"]).groupby(p["Team"]).sum() / p["w"].groupby(p["Team"]).sum()
    return ew("q_gap"), ew("r_pos"), ew("race_pace_gap")


def features(best, stints, res, rnd):
    real = res[res["round"] == rnd].set_index("Driver")
    # Liste des engagés = pilotes de la qualif/course (connue avant le week-end) ; les rookies de FP1 sont exclus
    f = fp_signals(best, stints, rnd).reindex(real.index)
    f["Team"] = f["Team"].fillna(real["Team"])
    fq, fr, fp = team_form(res, rnd)
    f["form_q"] = f["Team"].map(fq)
    f["form_r"] = f["Team"].map(fr)
    f["form_pace"] = f["Team"].map(fp) if len(fp) else np.nan
    f["no_fp"] = f["one_lap"].isna()
    # Trous : long run absent -> un tour ; un tour absent -> forme d'écurie ; sinon fond de grille
    f["long_run"] = f["long_run"].fillna(f["one_lap"])
    worst = np.nanmax(f[["one_lap", "long_run", "form_q"]].values) if f[["one_lap", "form_q"]].notna().any().any() else 5
    for c in ["one_lap", "long_run"]:
        f[c] = f[c].fillna(f["form_q"]).fillna(worst)
    f["form_q"] = f["form_q"].fillna(f["one_lap"])
    f["form_r"] = f["form_r"].fillna(f["form_r"].max() if f["form_r"].notna().any() else len(f))
    f["form_pace"] = f["form_pace"].fillna(f["long_run"])  # GP1 / écurie sans historique -> long run FP
    # Le réel du GP n (dont son rythme course) ne sert qu'à l'évaluation : seules ces colonnes sont jointes
    f = f.join(real[["q_pos", "grid", "r_pos", "r_class", "r_status"]], how="left")
    f["grid"] = f["grid"].where(f["grid"] > 0, len(f))  # départ des stands -> fond de grille
    f["rk_pace"], f["rk_form"], f["rk_rpace"] = rank(f["long_run"]), rank(f["form_r"]), rank(f["form_pace"])
    f["round"] = rnd
    return f


def rank(x):
    return x.rank(method="first")


def predict_q(f, w):
    z = lambda c: (f[c] - f[c].mean()) / (f[c].std() or 1)
    return rank(w[0] * z("one_lap") + w[1] * z("long_run") + w[2] * z("form_q"))


def predict_r(f, w, grid):
    return rank(w[0] * grid + w[1] * f["rk_pace"] + w[2] * f["rk_form"] + w[3] * f["rk_rpace"])


def mae(pred, real):
    m = real.notna() & pred.notna()
    return (pred[m] - real[m]).abs().mean() if m.any() else np.nan


def fit(hist, kind):
    """Choisit les poids qui minimisent l'écart moyen sur les GP passés (walk-forward)."""
    best_w, best_err = None, np.inf
    for w in (GRID if kind == "q" else GRID_R):
        errs = []
        for f in hist:
            if kind == "q":
                errs.append(mae(predict_q(f, w), f["q_pos"]))
            else:
                fin = f["r_class"].astype(str).str.isnumeric()
                grid = f["grid"] if kind == "r_q" else f["model_q"]  # R_fp : calé sur la qualif prédite
                errs.append(mae(predict_r(f, w, grid)[fin], f.loc[fin, "r_pos"]))
        e = np.nanmean(errs)
        if e < best_err:
            best_w, best_err = w, e
    return best_w


def front_lock(pred, grid, k):
    """Les k premiers de la grille (réelle ou prédite) gardent l'ordre de la grille ; le modèle classe le reste."""
    g = rank(grid)
    return rank(pred.where(g > k, g - 1000))


def fit_k(hist, raw, grid_col):
    """Taille du verrou : minimise (écart moyen global + écart moyen du top 5 réel) sur les GP passés."""
    best_k, best_e = 0, np.inf
    for k in LOCK_KS:
        e = []
        for f in hist:
            fin = f["r_class"].astype(str).str.isnumeric()
            p = front_lock(f[raw], f[grid_col], k)[fin].rank(method="first")
            r = f.loc[fin, "r_pos"].rank(method="first")
            e.append((p - r).abs().mean() + (p - r)[r <= 5].abs().mean())
        if np.mean(e) < best_e:
            best_k, best_e = k, np.mean(e)
    return best_k


def main():
    best, stints, res, evs = load()
    OUT.mkdir(exist_ok=True)
    hist, rows, weights = [], [], []
    for rnd in sorted(evs["round"]):
        f = features(best, stints, res, rnd)
        wq = fit(hist, "q") if len(hist) >= MIN_HISTORY else DEFAULT_WQ
        wr = fit(hist, "r_q") if len(hist) >= MIN_HISTORY else DEFAULT_WR
        wf = fit(hist, "r_fp") if len(hist) >= MIN_HISTORY else DEFAULT_WR
        f["base_q"] = rank(f["one_lap"])
        f["model_q"] = predict_q(f, wq) if len(hist) else f["base_q"]  # GP1 : pas de forme -> baseline
        f["base_r_fp"] = f["base_q"]
        f["base_r_q"] = rank(f["grid"])
        f["raw_r_fp"] = predict_r(f, wf, f["model_q"])
        f["raw_r_q"] = predict_r(f, wr, f["grid"])
        kf = fit_k(hist, "raw_r_fp", "model_q") if len(hist) >= MIN_HISTORY else DEFAULT_LOCK
        kq = fit_k(hist, "raw_r_q", "grid") if len(hist) >= MIN_HISTORY else DEFAULT_LOCK
        f["model_r_fp"] = front_lock(f["raw_r_fp"], f["model_q"], kf)
        f["model_r_q"] = front_lock(f["raw_r_q"], f["grid"], kq)
        rows.append(f.reset_index().rename(columns={"index": "Driver"}))
        weights.append(dict(round=rnd, wq_one_lap=wq[0], wq_long_run=wq[1], wq_form=wq[2],
                            wr_grid=wr[0], wr_pace=wr[1], wr_form=wr[2], wr_race_pace=wr[3],
                            wf_grid=wf[0], wf_pace=wf[1], wf_form=wf[2], wf_race_pace=wf[3], lock_q=kq, lock_fp=kf, calibrated=len(hist) >= MIN_HISTORY))
        hist.append(f)  # le GP n entre dans l'historique seulement après sa prédiction
    pd.concat(rows).to_csv(OUT / "predictions.csv", index=False)
    pd.DataFrame(weights).to_csv(OUT / "weights.csv", index=False)
    print(f"OK : {len(rows)} GP prédits -> output/predictions.csv, output/weights.csv")


if __name__ == "__main__":
    main()
