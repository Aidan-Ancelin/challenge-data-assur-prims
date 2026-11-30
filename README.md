# Data Challenge Assur Prims — prédire la charge incendie d'un contrat agricole

Projet réalisé dans le cadre du cours *Statistical Learning* (Centrale Nantes) sur le
[Challenge Data ENS n°161](https://challengedata.ens.fr/challenges/161) proposé par Crédit Agricole Assurances.

**Équipe :** Ancelin · Debare · Maudet

## Le problème

Pour chaque contrat d'assurance agricole, on prédit la charge incendie annuelle :
`CHARGE = FREQ × CM × ANNEE_ASSURANCE` (fréquence de sinistres × coût moyen × durée assurée).
La métrique est le RMSE sur `CHARGE`. Le benchmark fourni est un couple de GLM (Poisson pour la fréquence, Tweedie pour le coût).

## Résultat

| Soumission | Méthode | Score public (RMSE) |
| --- | --- | --- |
| Benchmark | GLM Poisson + GLM Tweedie | 5 617,6 |
| **V7 (retenue)** | 4 modèles LightGBM mélangés, stabilisés par graines + bagging | **5 598,7** (37 sur 408 au classement public) |

## Méthode en bref

1. **Préparation** : 233 variables texte ordonnées converties en nombres, 47 gardées en catégories, valeurs manquantes laissées à LightGBM.
2. **Quatre modèles LightGBM** évalués en validation croisée 5 plis :
   - fréquence (Poisson) × coût moyen constant,
   - fréquence (Poisson) × coût moyen modélisé (gamma, recalé),
   - Tweedie direct sur la prime pure (p = 1,5),
   - régression quadratique directe sur `CHARGE`.
3. **Mélange** des quatre par moindres carrés à poids positifs (NNLS), poids estimés hors échantillon.
4. **Stabilisation** : moyenne de plusieurs graines et bagging sur les plis de la validation croisée.

Le détail du raisonnement (ce qui a marché, ce qui n'a rien donné, et pourquoi) est dans le rapport.

## Organisation du dépôt

```
data/            données du challenge (non versionnées, voir ci-dessous)
notebooks/       pipeline_final.ipynb : le pipeline complet, commenté (+ version .html)
src/
  v4common.py    fonctions communes aux scripts
  experiments/   scripts des essais (validation croisée, réglages, validations répétées)
  submissions/   scripts qui ont produit les soumissions successives (V1 à V8)
rapport/         rapport final (.tex et .pdf)
```

## Reproduire

1. Télécharger les données sur la [page du challenge](https://challengedata.ens.fr/challenges/161)
   (inscription requise ; elles ne peuvent pas être redistribuées) et placer dans `data/` :
   `train_input.csv`, `train_output.csv`, `test_input.csv`.
2. Installer les dépendances (Python ≥ 3.10) :
   ```
   pip install pandas numpy scipy lightgbm matplotlib jupyter
   ```
3. Ouvrir et exécuter `notebooks/pipeline_final.ipynb`.
   Il refait tout le pipeline (environ 45 min sur un portable avec 8 Go de RAM) et écrit `submission_final.csv`.
   Pour un essai rapide, mettre `SAMPLE = 50_000` dans la première cellule.

**Remarque :** le notebook est le seul point d'entrée qui se relance tel quel. Les scripts de `src/`
retracent l'historique des expériences mais lisent des fichiers intermédiaires (`.pkl`) qui ne sont pas dans le dépôt.

## Utilisation de l'IA générative

Une partie du code et l'aide à la rédaction ont été réalisées avec l'assistance de Claude (Anthropic).
Le code a été relu et exécuté par l'équipe ; les choix de modélisation et l'analyse des résultats sont les nôtres.
