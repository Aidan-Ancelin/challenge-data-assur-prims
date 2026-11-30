"""V5 = recette de la V2 (fréquence x coût constant, fréquence x coût gamma, Tweedie 1,5, régression MSE ;
poids NNLS de la V2) avec chaque modèle moyenné sur 3 graines. Seul le Tweedie 1,5 est ré-entraîné ici :
fxsev, mse et freq (3 graines) viennent de test_preds_v4.pkl."""
import json, pickle, time, numpy as np, pandas as pd, lightgbm as lgb, warnings
from v4common import load, BASE
warnings.filterwarnings("ignore"); t0 = time.time()
d = load()
X = d["X"].drop(columns=[c for c in d["X"].columns if c.startswith("DEP_")]); Xt = d["Xt"][X.columns]
CH, AA, N, AAt, ids = d["CH"], d["AA"], d["N"], d["AAt"], d["ids"]; CHp = np.maximum(CH, 0)
w = json.load(open("blend.json"))["weights"]                       # poids V2 : fxcm, fxsev, tweedie(1,5), mse
it15 = int(np.mean(json.load(open("cv_results.json"))["iters"]["tweedie"]) * 1.1)
print("poids V2", {k: round(v, 3) for k, v in w.items()}, "| itérations Tweedie 1,5 :", it15, flush=True)
tw15 = np.mean([lgb.train({**BASE, "objective": "tweedie", "tweedie_variance_power": 1.5, "seed": s},
                          lgb.Dataset(X, CHp / AA, weight=AA), it15).predict(Xt) * AAt for s in [0, 1, 2]], 0)
print("Tweedie 1,5 (3 graines) ok", round(time.time() - t0), "s", flush=True)
p4 = pickle.load(open("test_preds_v4.pkl", "rb"))                  # fxsev, mse, freq déjà moyennés sur 3 graines
cm_bar = CH.sum() / N.sum(); fxcm = p4["freq"] * cm_bar * AAt
charge = np.maximum(w["fxcm"] * fxcm + w["fxsev"] * p4["fxsev"] + w["tweedie"] * tw15 + w["mse"] * p4["mse"], 0)
sub = pd.DataFrame({"ID": ids, "FREQ": p4["freq"], "CM": charge / (p4["freq"] * AAt), "ANNEE_ASSURANCE": AAt, "CHARGE": charge})
sub.to_csv("submission_V5.csv", index=False)
ex = pd.read_csv("submission_example.csv"); v2 = pd.read_csv("submission_V2.csv"); v4 = pd.read_csv("submission_V4.csv")
print("colonnes", list(sub.columns) == list(ex.columns), "| ID", (sub.ID.values == ex.ID.values).all(), "| NaN", sub.isna().sum().sum(),
      "| neg", (sub[["FREQ", "CM", "CHARGE"]] < 0).sum().sum(), "| cohérence", np.abs(sub.FREQ * sub.CM * sub.ANNEE_ASSURANCE - sub.CHARGE).max())
print("CHARGE moy", sub.CHARGE.mean().round(1), "| corr V2", np.corrcoef(sub.CHARGE, v2.CHARGE)[0, 1].round(4), "| corr V4", np.corrcoef(sub.CHARGE, v4.CHARGE)[0, 1].round(4), "| écrit submission_V5.csv")
