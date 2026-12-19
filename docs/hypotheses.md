# Hypothèses du modèle de prédiction

Mesuré = issu de FastF1 (temps, positions, statuts, pneus, pluie). Supposé = choisi par nous, à valider.

| Paramètre | Valeur | Statut | Justification |
|---|---|---|---|
| Long run minimum | 5 tours propres | Supposé | En dessous, la moyenne est trop bruitée par la gestion du pneu. |
| Filtre tours d'un stint | < 104 % de la médiane | Supposé | Écarte trafic et erreurs sans couper la dégradation normale. |
| Tours retenus | Drapeau vert, hors in/out lap, non supprimés | Mesuré (filtre) | `TrackStatus`, `PitInTime`, `PitOutTime`, `Deleted`. |
| Effet essence en course | 0,06 s par tour d'essence restant | Supposé | ~1,6 kg/tour x ~0,035 s/kg. Sert à corriger le rythme course des GP passés. |
| Rythme course | Médiane des tours propres (hors tour 1), >= 10 tours, < 104 % de la médiane du pilote | Mesuré (filtre) | Agrégé par écurie, demi-vie de 3 GP. |
| Probabilité d'abandon | Taux écurie rétréci vers le taux saison, K = 8 départs ; 8 % au GP 1 | Supposé (forme), mesuré (taux) | Peu d'abandons par écurie : sans rétrécissement, une écurie à 0 abandon aurait 0 %. |
| Probabilité SC ou drapeau rouge | Fréquence saison passée, lissage de Laplace | Mesuré (fréquence) | Seule la saison analysée est utilisée : pas d'historique par circuit. |
| Aléa de course | Gaussien sur le rang ; écart-type = erreurs passées du modèle, avec/sans SC ; multiplicateur dans {0,4 ; 0,55 ; 0,7 ; 0,85 ; 1 ; 1,2} calé walk-forward | Calé | Minimise le Brier victoire + podium + points sur les GP passés. |
| Verrou de l'avant de grille | Les k premiers de la grille (réelle ou prédite) gardent leur ordre ; k dans {0..6}, 3 avant calage | Calé | Minimise (écart moyen global + écart moyen du top 5 réel) sur les GP passés. Calé à 4-5 (grille connue), 5-6 (FP seules). |
| Charge d'essence en FP | Inconnue | Non mesurable | Les écuries ne la publient pas ; c'est la principale limite du signal long run. |
