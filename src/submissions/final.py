"""Entraînement final sur tout le train + prédiction du test + fichier de soumission.
Les poids du mélange et le nombre d'itérations viennent de la validation croisée (cv.py)."""
import pandas as pd, numpy as np, lightgbm as lgb, json, sys, warnings
from scipy.optimize import nnls
warnings.filterwarnings("ignore")

cv = json.load(open("cv_results.json"))
oof = pd.read_pickle("oof.pkl")
y = pd.read_csv("train_output.csv")
CH = y.CHARGE.values
comps = ["fxcm", "fxsev", "tweedie", "mse"]

# Poids du mélange : moindres carrés non négatifs sur les prédictions hors échantillon
w, _ = nnls(oof[comps].values, CH)
blend_oof = oof[comps].values @ w
rmse = lambda p: float(np.sqrt(np.mean((CH - p) ** 2)))
print("poids", dict(zip(comps, w.round(3))), "RMSE OOF mélange", round(rmse(blend_oof), 1))
json.dump({"weights": dict(zip(comps, w.tolist())), "rmse_blend_oof": rmse(blend_oof)}, open("blend.json", "w"))

Ftr = pd.read_pickle("Ftr.pkl"); Fte = pd.read_pickle("Fte.pkl")
cols = [c for c in Ftr.columns if c not in ("ID", "ANNEE_ASSURANCE")]
ordbase = {c[:-5] for c in cols if c.endswith("__ord")}
feat = [c for c in cols if not (c.endswith("__cat") and c[:-5] in ordbase)]
X, Xt = Ftr[feat], Fte[feat]
AA, AAt = y.ANNEE_ASSURANCE.values, Fte.ANNEE_ASSURANCE.values
N = np.round(y.FREQ.values * AA)
ids = Fte.ID.values
del Ftr

base = dict(learning_rate=0.03, num_leaves=15, min_child_samples=300, feature_fraction=0.5,
            bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=2, max_bin=63)
it = {k: int(np.mean(v) * 1.1) for k, v in cv["iters"].items() if v}
print("itérations", it, flush=True)

# Fréquence : Poisson sur le nombre de sinistres avec offset log(ANNEE_ASSURANCE)
mf = lgb.train({**base, "objective": "poisson"}, lgb.Dataset(X, N, init_score=np.log(AA)), it["freq"])
freq_t = np.exp(mf.predict(Xt, raw_score=True))
cm_bar = CH.sum() / N.sum()
pred = {"fxcm": freq_t * cm_bar * AAt}

# Sévérité : gamma sur les sinistres à coût positif, recalée sur le coût moyen observé
cmv = np.where(N > 0, CH / np.maximum(N, 1), 0)
pos = (N > 0) & (cmv > 0)
ms = lgb.train({**base, "objective": "gamma", "min_child_samples": 100, "num_leaves": 7},
               lgb.Dataset(X[pos], cmv[pos], weight=N[pos]), 300)
p0 = (CH == 0)[N > 0].mean()
scale = cm_bar / np.average(ms.predict(X[N > 0]) * (1 - p0), weights=N[N > 0])
pred["fxsev"] = freq_t * ms.predict(Xt) * (1 - p0) * scale * AAt
print("fréquence + sévérité ok", flush=True)

# Tweedie direct sur la prime pure
CHp = np.maximum(CH, 0)
mt = lgb.train({**base, "objective": "tweedie", "tweedie_variance_power": 1.5},
               lgb.Dataset(X, CHp / AA, weight=AA), it["tweedie"])
pred["tweedie"] = mt.predict(Xt) * AAt

# Régression directe (perte quadratique = la métrique)
mm = lgb.train({**base, "objective": "regression", "min_child_samples": 1000},
               lgb.Dataset(X, CH), it["mse"])
pred["mse"] = mm.predict(Xt)
print("tous les modèles ok", flush=True)

P = np.column_stack([pred[c] for c in comps])
charge = np.maximum(P @ w, 0)
# Décomposition cohérente : CHARGE = FREQ × CM × ANNEE_ASSURANCE
cm = charge / (freq_t * AAt)
sub = pd.DataFrame({"ID": ids, "FREQ": freq_t, "CM": cm, "ANNEE_ASSURANCE": AAt, "CHARGE": charge})
out = sys.argv[1] if len(sys.argv) > 1 else "submission_V1.csv"
sub.to_csv(out, index=False)
pd.DataFrame(pred).assign(ID=ids).to_pickle("test_preds.pkl")
print(sub.describe().T.round(3))
print("écrit", out)

# importance des variables (gain) du modèle de fréquence
imp = pd.Series(mf.feature_importance("gain"), index=feat).sort_values(ascending=False)
imp.head(30).to_csv("importance_freq.csv")
