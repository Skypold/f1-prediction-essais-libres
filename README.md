# Prédire la qualif et la course F1 depuis les essais libres

[![démo en ligne](https://img.shields.io/badge/démo-en%20ligne-e10600?style=flat-square)](https://skypold.github.io/f1-prediction-essais-libres/) ![MIT](https://img.shields.io/badge/licence-MIT-blue?style=flat-square) ![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white) [![FastF1](https://img.shields.io/badge/data-FastF1-ff8000?style=flat-square)](https://github.com/theOehrly/Fast-F1) ![No build](https://img.shields.io/badge/HTML-single%20file%2C%20no%20build-555?style=flat-square)

À partir des essais libres (FP1, FP2, FP3) d'un Grand Prix, ce projet prédit le classement de la qualification et de la course, puis mesure, GP après GP, si la prédiction était juste. Chaque prédiction est faite **comme si on était le vendredi soir** : seuls les essais du GP et les résultats des GP précédents sont utilisés.

Le résultat est une page web autonome : courbe de précision sur la saison, tableau par GP, détail pilote par pilote, probabilités de victoire, podium, points et abandon.

**[Voir le rapport de démo en ligne, saison 2026](https://skypold.github.io/f1-prediction-essais-libres/)**

## Lancer en 2 minutes

1. Installer [Python 3.9 ou plus](https://www.python.org/downloads/) (sous Windows, cocher « Add python.exe to PATH »).
2. Télécharger ce dépôt (bouton vert **Code** → **Download ZIP**) et le décompresser.
3. Double-cliquer sur **`lancer.bat`** (Windows) ou taper `bash lancer.sh` dans un terminal ouvert dans le dossier (Mac, Linux).

Au premier lancement, le script installe ce qu'il faut puis télécharge les données de la saison (environ 15 s et 12 Mo par GP). Le rapport s'ouvre tout seul à la fin. Les lancements suivants réutilisent les données déjà téléchargées.

| Pour… | Commande |
|---|---|
| Analyser la saison en cours | `lancer.bat` |
| Analyser une autre saison (testé sur 2025 et 2026) | `lancer.bat --year 2025` |
| Mettre à jour après un nouveau GP | `lancer.bat` (seul le nouveau GP est téléchargé) |

> **Limite du service de données.** FastF1 autorise 500 requêtes par heure, soit environ 17 GP téléchargés par heure. Si la limite est atteinte, le rapport est calculé sur les GP déjà téléchargés : relancer une heure plus tard pour compléter la saison.

## Ce que prédit le modèle

| Cible | Données utilisées | Comparé à (baseline) |
|---|---|---|
| Qualification | Meilleur tour en FP, rythme en long run, forme de l'écurie sur les GP précédents | Ordre du meilleur tour en FP |
| Course, depuis les FP seules | Qualif prédite + rythme + forme + rythme course des GP précédents | Ordre de la qualif prédite par la baseline |
| Course, grille connue | Grille réelle + mêmes signaux | Ordre de la grille |
| Probabilités | 5 000 courses simulées par GP : aléa de course, abandons selon la fiabilité de l'écurie, SC | Même simulation avec la baseline et un taux d'abandon unique |

Les poids des signaux sont recalés avant chaque GP, uniquement sur les GP déjà courus (validation *walk-forward*). Aucun résultat futur n'est utilisé.

## Résultats, saison 2026 (23 GP)

Écart moyen entre position prédite et position réelle (plus bas = mieux) :

| Cible | Modèle | Baseline | Pole / vainqueur trouvé |
|---|---|---|---|
| Qualification | **2,07** | 2,30 | 26 % (baseline 17 %) |
| Course, FP seules | **2,27** | 2,34 | 30 % (baseline 30 %) |
| Course, grille connue | **2,32** | 2,40 | 70 % (baseline 70 %) |

Ce qu'il faut en retenir :
- **En qualif**, la forme récente de l'écurie corrige utilement le meilleur tour en essais, qui est brouillé par l'essence et les programmes de roulage.
- **En course**, la grille reste la meilleure information pour la tête. Le modèle apporte surtout au milieu de peloton, sur l'entrée dans les points et sur les abandons.
- **Le SC** ne se prédit pas mieux que pile ou face avec une seule saison de données.
- Sur 23 GP, les écarts de 0,1 à 0,2 position restent proches du bruit statistique.

## Mesuré ou supposé

Les temps au tour, pneus, drapeaux, résultats, abandons et SC sont **mesurés** (données officielles via [FastF1](https://github.com/theOehrly/Fast-F1)). La charge d'essence en essais n'est pas publiée par les écuries : elle reste **inconnue**. Les autres réglages (écart entre gommes, effet de l'essence en course, etc.) sont **supposés ou calés** et listés avec leur justification dans [docs/hypotheses.md](docs/hypotheses.md).

## Organisation

```
lancer.bat / lancer.sh   lancement en un clic
run.py                   enchaîne les étapes et ouvre le rapport
src/extract.py           téléchargement FastF1 : essais, qualif, course
src/model.py             prédictions qualif et course (walk-forward)
src/evaluate.py          précision GP par GP vs baseline
src/prob.py              simulation Monte Carlo (abandons, SC, probabilités)
src/report.py            génère output/rapport.html
docs/                    rapport de démo et hypothèses
```

Seules dépendances : `fastf1`, `pandas`, `numpy`.

## Auteur

Paul-Émile Ducatel, ingénieur génie industriel. Projet personnel autour de la stratégie et de la performance en F1. Licence MIT.

*Projet non officiel, sans lien avec la Formule 1, la FIA ou les écuries. Données : FastF1.*

<!-- portfolio -->
## Autres projets F1

- [Pit Wall Strategy](https://github.com/Skypold/pit-wall-strategy) · Simulateur de stratégie de course calé sur la saison 2026
- [Race Engineer](https://github.com/Skypold/f1-race-engineer) · Replay des séances 2026, arrêts aux stands, stratégie, analyste
- [Braking Lab](https://github.com/Skypold/f1-braking-lab) · Freinage de deux pilotes comparé virage par virage
- [Twin Garage](https://github.com/Skypold/f1-twin-garage) · Garage 3D d'un jumeau numérique F1 2026
- [Ride Height vs Plank Wear](https://github.com/Skypold/f1-ride-height-plank) · Effet de sol, hauteur de caisse et usure du patin
- [PU Thermal Efficiency](https://github.com/Skypold/f1-pu-thermal-efficiency) · Ce que vaut un point de rendement thermique
- [Le Muret](https://github.com/Skypold/le-muret-releases) · Télémétrie simracing et stratégie (ex Pit Wall Télémétrie) : AC EVO, F1 25, Forza Horizon 6, F1 Manager 2024
