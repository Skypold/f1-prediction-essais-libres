"""Point d'entrée unique : télécharge les données, prédit, évalue et ouvre le rapport.

    python run.py                 saison en cours (ou la précédente si aucune course n'a eu lieu)
    python run.py --year 2025     une autre saison (2018 et après)
    python run.py --skip-extract  recalcule sans re-télécharger (après une modification du modèle)
"""
import argparse
import subprocess
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = ["extract", "model", "evaluate", "prob", "report"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int)
    ap.add_argument("--skip-extract", action="store_true")
    ap.add_argument("--no-open", action="store_true", help="ne pas ouvrir le rapport à la fin")
    a = ap.parse_args()

    for step in STEPS:
        if step == "extract" and a.skip_extract:
            continue
        print(f"\n=== {step} ===")
        cmd = [sys.executable, "-u", str(ROOT / "src" / f"{step}.py")]
        if step == "extract" and a.year:
            cmd += ["--year", str(a.year)]
        if subprocess.run(cmd, cwd=ROOT).returncode:
            sys.exit(f"\nÉchec à l'étape « {step} ». Le message d'erreur est juste au-dessus.")

    report = ROOT / "output" / "rapport.html"
    print(f"\nTerminé. Rapport : {report}")
    if not a.no_open:
        webbrowser.open(report.as_uri())


if __name__ == "__main__":
    main()
