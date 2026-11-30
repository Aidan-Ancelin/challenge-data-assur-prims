"""V6 = recette V2/V5 (4 modèles, Tweedie 1,5, poids NNLS de la V2) avec 5 graines par modèle au lieu de 3.
Réutilise les moyennes à 3 graines (seeds 0,1,2) de test_preds_v4.pkl pour freq et mse, ajoute les seeds 3 et 4."""
import json, pickle, time, numpy as np, pandas as pd, lightgbm as lgb, warnings
from v4common import load, BASE
warnings.filterwarnings("ignore"); t0 = time.time()
d = load()
X = d["X"].drop(columns=[c for c in d["X"].columns if c.startswith("DEP_")]); Xt = d["Xt"][X.columns]
CH, AA, N, AAt, ids = d["CH"], d["AA"], d["N"], d["AAt"], d["ids"]; CHp = np.maximum(CH, 0)
w = json.load(open("blend.json"))["weights"]
it15 = int(np.mean(json.load(open("cv_results.json"))["iters"]["tweedie"]) * 1.1)
it_mse = int(np.mean(json.load(open("cv_results.json"))["iters"]["mse"]) * 1.1)
it_freq = int(np.mean(json.load(open("cv_results.json"))["iters"]["freq"]) * 1.1)
p4 = pickle.load(open("test_preds_v4.pkl", "rb"))
SEEDS_NEW = [3, 4]
# Tweedie 1,5 : 5 graines
tw15 = np.mean([lgb.train({**BASE, "objective": "tweedie", "tweedie_variance_power": 1.5, "seed": s}, lgb.Dataset(X, CHp / AA, weight=AA), it15).predict(Xt) * AAt for s in range(5)], 0)
print("tweedie ok", round(time.time() - t0), flush=True)
# mse : 3 graines existantes + 2
mse_new = [lgb.train({**BASE, "objective": "regression", "min_child_samples": 1000, "seed": s}, lgb.Dataset(X, CH), it_mse).predict(Xt) for s in SEEDS_NEW]
mse5 = (3 * p4["mse"] + sum(mse_new)) / 5
print("mse ok", round(time.time() - t0), flush=True)
# fréquence : 3 graines existantes + 2
freq_new = [lgb.train({**BASE, "objective": "poisson", "seed": s}, lgb.Dataset(X, N / AA, weight=AA), it_freq).predict(Xt) for s in SEEDS_NEW]
freq5 = (3 * p4["freq"] + sum(freq_new)) / 5
print("freq ok", round(time.time() - t0), flush=True)
# coût gamma : 5 graines (rapide)
cmv = np.where(N > 0, CH / np.maximum(N, 1), 0); pos = (N > 0) & (cmv > 0); claims = N > 0
sev_models = [lgb.train({**BASE, "objective": "gamma", "min_child_samples": 100, "num_leaves": 7, "seed": s}, lgb.Dataset(X[pos], cmv[pos], weight=N[pos]), 300) for s in range(5)]
p0 = (CH == 0)[claims].mean(); cm_bar = CH.sum() / N.sum()
k = cm_bar / np.average(np.mean([m.predict(X[claims]) for m in sev_models], 0) * (1 - p0), weights=N[claims])
fxsev = freq5 * np.mean([m.predict(Xt) for m in sev_models], 0) * (1 - p0) * k * AAt
fxcm = freq5 * cm_bar * AAt
charge = np.maximum(w["fxcm"] * fxcm + w["fxsev"] * fxsev + w["tweedie"] * tw15 + w["mse"] * mse5, 0)
sub = pd.DataFrame({"ID": ids, "FREQ": freq5, "CM": charge / (freq5 * AAt), "ANNEE_ASSURANCE": AAt, "CHARGE": charge})
sub.to_csv("submission_V6.csv", index=False)
ex = pd.read_csv("submission_example.csv"); v5 = pd.read_csv("submission_V5.csv")
print("colonnes", list(sub.columns) == list(ex.columns), "| ID", (sub.ID.values == ex.ID.values).all(), "| NaN", sub.isna().sum().sum(),
      "| neg", (sub[["FREQ", "CM", "CHARGE"]] < 0).sum().sum(), "| cohérence", np.abs(sub.FREQ * sub.CM * sub.ANNEE_ASSURANCE - sub.CHARGE).max())
print("CHARGE moy", sub.CHARGE.mean().round(1), "| corr V5", np.corrcoef(sub.CHARGE, v5.CHARGE)[0, 1].round(4), "| écrit submission_V6.csv", round(time.time() - t0))
