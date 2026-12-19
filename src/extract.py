"""Étape 1 : extraction des essais libres et des résultats réels d'une saison.

Télécharge les données via FastF1 (la première fois) et les garde dans un cache local :
le dossier cache/ du projet, ou celui indiqué par la variable d'environnement F1_CACHE.
Sorties (data/) :
  fp_best.csv    meilleur tour par pilote et par séance FP
  fp_stints.csv  long runs (stints >= MIN_STINT tours propres) par pilote et par séance FP
  results.csv    résultats réels : qualif (position, Q1/Q2/Q3) et course (grille, arrivée, statut)
  events.csv     liste des week-ends traités (format, séances FP disponibles)

Usage : python src/extract.py                 (saison en cours, tous les GP courus)
        python src/extract.py --year 2025     (une autre saison)
        python src/extract.py --round 5       (un seul GP, pour tester)
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import fastf1
from fastf1.req import RateLimitExceededError

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("F1_CACHE") or ROOT / "cache")
DATA = ROOT / "data"
YEAR = None            # fixé dans main() (--year, sinon saison en cours)
MIN_STINT = 5          # tours propres minimum pour un long run
FUEL_S_PER_LAP = 0.06  # s gagnées par tour d'essence brûlé (supposé, ~1,6 kg/tour x ~0,035 s/kg)
MIN_RACE_LAPS = 10     # tours propres minimum pour un rythme course
STINT_CUT = 1.04      # on écarte les tours > 104 % de la médiane du stint (trafic, erreur)

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
CACHE.mkdir(parents=True, exist_ok=True)
fastf1.Cache.enable_cache(str(CACHE))
fastf1.set_log_level("ERROR")


def td(s):
    """Timedelta -> secondes (NaN si absent)."""
    return s.dt.total_seconds()


def clean_laps(laps):
    """Tours exploitables : chronométrés, non supprimés, hors in/out lap, drapeau vert."""
    l = laps.copy()
    l["t"] = td(l["LapTime"])
    ok = l["t"].notna()
    ok &= l["PitInTime"].isna() & l["PitOutTime"].isna()
    if "Deleted" in l:
        ok &= l["Deleted"].fillna(False) == False  # noqa: E712
    ok &= l["TrackStatus"].astype(str).str.fullmatch(r"1+").fillna(False)
    return l[ok]


def fp_features(ev, sess_name):
    s = fastf1.get_session(YEAR, ev["RoundNumber"], sess_name)
    s.load(laps=True, telemetry=False, weather=True, messages=False)
    laps = clean_laps(s.laps)
    wet = bool(s.weather_data["Rainfall"].any()) if s.weather_data is not None and len(s.weather_data) else False
    base = dict(round=ev["RoundNumber"], event=ev["EventName"], session=sess_name, wet_session=wet)

    best = (laps.sort_values("t").groupby("Driver", as_index=False).first()
            [["Driver", "Team", "t", "Compound", "TyreLife"]]
            .rename(columns={"t": "best_s", "Compound": "best_compound", "TyreLife": "best_tyre_life"}))
    best["n_laps"] = best["Driver"].map(laps.groupby("Driver").size())
    best = best.assign(**base)

    rows = []
    for (drv, stint), g in laps.groupby(["Driver", "Stint"]):
        med = g["t"].median()
        g = g[g["t"] < med * STINT_CUT].sort_values("LapNumber")
        if len(g) < MIN_STINT:
            continue
        slope = np.polyfit(g["TyreLife"].astype(float), g["t"], 1)[0] if g["TyreLife"].nunique() > 1 else np.nan
        rows.append(dict(base, Driver=drv, Team=g["Team"].iloc[0], stint=int(stint),
                         compound=g["Compound"].iloc[0], n=len(g), mean_s=g["t"].mean(),
                         median_s=g["t"].median(), slope_s_per_lap=slope,
                         tyre_life_start=float(g["TyreLife"].min())))
    return best, pd.DataFrame(rows), wet


def q_from_laps(ev):
    q = fastf1.get_session(YEAR, ev["RoundNumber"], "Q")
    q.load(laps=True, telemetry=False, weather=False, messages=False)
    parts = q.laps.split_qualifying_sessions()
    best = {}
    for i, p in enumerate(parts):
        if p is None or p.empty:
            continue
        b = p.assign(t=td(p["LapTime"])).dropna(subset=["t"]).groupby("Driver")["t"].min()
        for d, t in b.items():
            best.setdefault(d, {})[f"q{i + 1}_s"] = t
    team = q.laps.groupby("Driver")["Team"].first()
    key = lambda d: tuple((0, best[d][k]) if k in best[d] else (1, 0) for k in ("q3_s", "q2_s", "q1_s"))
    order = sorted(best, key=key)
    print(f"  i {ev['EventName']} : qualif reconstruite depuis les tours", file=sys.stderr)
    return [dict(round=ev["RoundNumber"], Driver=d, Team=team.get(d), q_pos=i + 1,
                 q1_s=best[d].get("q1_s", np.nan), q2_s=best[d].get("q2_s", np.nan),
                 q3_s=best[d].get("q3_s", np.nan)) for i, d in enumerate(order)]


def race_pace(r):
    """Rythme course mesuré : médiane des tours propres, corrigée de l'essence (supposé FUEL_S_PER_LAP)."""
    laps = clean_laps(r.laps)
    laps = laps[laps["LapNumber"] > 1]
    n_tot = r.laps["LapNumber"].max()
    laps = laps.assign(tc=laps["t"] - FUEL_S_PER_LAP * (n_tot - laps["LapNumber"]))
    laps = laps[laps["tc"] < laps.groupby("Driver")["tc"].transform("median") * STINT_CUT]
    g = laps.groupby("Driver")["tc"].agg(["median", "size"])
    g = g[g["size"] >= MIN_RACE_LAPS]
    out = pd.DataFrame({"Driver": g.index, "race_pace_s": g["median"].values, "race_laps": g["size"].values})
    out["race_pace_gap"] = (out["race_pace_s"] / out["race_pace_s"].min() - 1) * 100
    return out


def results(ev):
    out = []
    q = fastf1.get_session(YEAR, ev["RoundNumber"], "Q")
    q.load(laps=False, telemetry=False, weather=False, messages=False)
    for _, r in q.results.iterrows():
        out.append(dict(round=ev["RoundNumber"], Driver=r["Abbreviation"], Team=r["TeamName"],
                        q_pos=r["Position"], q1_s=r["Q1"].total_seconds() if pd.notna(r["Q1"]) else np.nan,
                        q2_s=r["Q2"].total_seconds() if pd.notna(r["Q2"]) else np.nan,
                        q3_s=r["Q3"].total_seconds() if pd.notna(r["Q3"]) else np.nan))
    if not out:  # résultats officiels absents du cache : on reconstruit Q1/Q2/Q3 depuis les tours
        out = q_from_laps(ev)
    qdf = pd.DataFrame(out)
    r = fastf1.get_session(YEAR, ev["RoundNumber"], "R")
    r.load(laps=True, telemetry=False, weather=True, messages=False)
    pace = race_pace(r)
    rdf = r.results[["Abbreviation", "TeamName", "GridPosition", "Position", "ClassifiedPosition", "Status", "Points"]]
    rdf = rdf.rename(columns={"Abbreviation": "Driver", "TeamName": "Team_r", "GridPosition": "grid",
                              "Position": "r_pos", "ClassifiedPosition": "r_class", "Status": "r_status",
                              "Points": "r_points"})
    rain = bool(r.weather_data["Rainfall"].any()) if r.weather_data is not None and len(r.weather_data) else False
    df = qdf.merge(rdf, on="Driver", how="outer")
    df["Team"] = df["Team"].fillna(df.pop("Team_r"))
    df = df.merge(pace, on="Driver", how="left")
    df["round"] = ev["RoundNumber"]
    df["wet_race"] = rain
    ts = "".join(r.laps["TrackStatus"].dropna().astype(str))  # codes : 4 = SC, 5 = rouge, 6/7 = VSC
    df["had_sc"], df["had_vsc"], df["had_red"] = "4" in ts, ("6" in ts or "7" in ts), "5" in ts
    return df


def main():
    global YEAR
    ap = argparse.ArgumentParser(description="Extraction FastF1 : essais libres et résultats d'une saison")
    ap.add_argument("--year", type=int, help="saison (défaut : la saison en cours, ou la précédente si aucune course)")
    ap.add_argument("--round", type=int, help="un seul GP (numéro de manche)")
    a = ap.parse_args()
    DATA.mkdir(exist_ok=True)

    done = lambda y: (s := fastf1.get_event_schedule(y, include_testing=False))[
        s["EventDate"] < pd.Timestamp.now() - pd.Timedelta(days=1)]  # course courue et publiée
    YEAR = a.year or pd.Timestamp.now().year
    sched = done(YEAR)
    if sched.empty and not a.year:
        YEAR -= 1
        sched = done(YEAR)
    if a.round:
        sched = sched[sched["RoundNumber"] == a.round]
    if sched.empty:
        sys.exit(f"Aucun GP couru trouvé pour la saison {YEAR}.")
    print(f"Saison {YEAR} : {len(sched)} GP. Cache : {CACHE}")
    print("Premier lancement : téléchargement des données, compter environ 15 s et 12 Mo par GP.\n")

    bests, stints, res, evs = [], [], [], []
    limited = False
    for _, ev in sched.iterrows():
        sprint = "sprint" in str(ev["EventFormat"]).lower()
        fps = ["FP1"] if sprint else ["FP1", "FP2", "FP3"]
        got, wet_any = [], False
        try:
            for fp in fps:
                try:
                    b, st, wet = fp_features(ev, fp)
                    bests.append(b); stints.append(st); got.append(fp); wet_any |= wet
                except RateLimitExceededError:
                    raise
                except Exception as e:  # séance annulée ou données indisponibles
                    print(f"  ! {ev['EventName']} {fp} : données indisponibles ({e})")
            res.append(results(ev))
        except RateLimitExceededError:
            limited = True
            break
        except Exception as e:
            print(f"  ! {ev['EventName']} : résultats indisponibles, GP ignoré ({e})")
            continue
        evs.append(dict(year=YEAR, round=ev["RoundNumber"], event=ev["EventName"], date=ev["EventDate"].date(),
                        sprint=sprint, fp_sessions="+".join(got), wet_fp=wet_any))
        print(f"R{ev['RoundNumber']:>2} {ev['EventName']:<28} FP={'+'.join(got) or '-'}")

    if not evs:
        sys.exit("Aucun GP téléchargé (limite FastF1 de 500 requêtes par heure atteinte ?). Relancer dans une heure.")
    suffix = f"_r{a.round}" if a.round else ""
    pd.concat(bests).to_csv(DATA / f"fp_best{suffix}.csv", index=False)
    pd.concat(stints).to_csv(DATA / f"fp_stints{suffix}.csv", index=False)
    pd.concat(res).to_csv(DATA / f"results{suffix}.csv", index=False)
    pd.DataFrame(evs).to_csv(DATA / f"events{suffix}.csv", index=False)
    print(f"OK : {len(evs)} GP -> {DATA}")
    if limited:
        print(f"\n  /!\\ Limite du service de données atteinte (FastF1 : 500 requêtes par heure).\n"
              f"      {len(evs)} GP sur {len(sched)} sont téléchargés et gardés en cache.\n"
              f"      Le rapport est calculé sur ces {len(evs)} GP. Relancer dans une heure pour compléter la saison.\n")


if __name__ == "__main__":
    main()
