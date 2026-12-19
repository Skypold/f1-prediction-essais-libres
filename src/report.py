"""Étape 5 : page HTML autonome (output/rapport.html), sans bibliothèque externe."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"


def main():
    m = pd.read_csv(OUT / "metrics.csv")
    p = pd.read_csv(OUT / "predictions.csv")
    w = pd.read_csv(OUT / "weights.csv")
    ev = pd.read_csv(ROOT / "data" / "events.csv")
    cols = ["round", "Driver", "Team", "q_pos", "grid", "r_pos", "r_class", "base_q", "model_q",
            "base_r_fp", "model_r_fp", "base_r_q", "model_r_q", "no_fp"]
    p = p[cols].round(2).astype(object).where(p[cols].notna(), None)  # NaN -> null en JSON
    data = dict(metrics=m.round(3).to_dict("records"), preds=p.to_dict("records"),
                weights=w.to_dict("records"), events=ev.astype(str).to_dict("records"),
                probas=pd.read_csv(OUT / "probas.csv")[["round", "mode", "Driver", "p_win", "p_podium", "p_points", "p_dnf"]]
                .round(3).to_dict("records"),
                pmetrics=pd.read_csv(OUT / "prob_metrics.csv").round(4).to_dict("records"),
                sc=pd.read_csv(OUT / "sc.csv").round(3).to_dict("records"))
    html = (ROOT / "src" / "report_template.html").read_text(encoding="utf-8")
    html = html.replace("/*__DATA__*/null", json.dumps(data, ensure_ascii=False, default=str))
    (OUT / "rapport.html").write_text(html, encoding="utf-8")
    print(f"OK : {OUT / 'rapport.html'}")


if __name__ == "__main__":
    main()
