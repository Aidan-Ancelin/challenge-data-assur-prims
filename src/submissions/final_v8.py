"""V8 = moyenne, à poids égal par modèle, de : V6 (5 graines, tout le train), bag5 (V7, 5 plis) et bag10 (10 plis, nouveau tirage).
Même recette V2 (fxcm, fxsev, Tweedie 1,5, mse), mêmes poids NNLS."""
import json, pickle, time, numpy as np, pandas as pd, lightgbm as lgb, warnings
from v4common import load, BASE
warnings.filterwarnings("ignore"); t0 = time.time()
d = load()
X = d["X"].drop(columns=[c for c in d["X"].columns if c.startswith("DEP_")]); Xt = d["Xt"][X.columns]
CH, AA, N, AAt, ids = d["CH"], d["AA"], d["N"], d["AAt"], d["ids"]; CHp = np.maximum(CH, 0)
w = json.load(open("blend.json"))["weights"]
fold = np.random.RandomState(7).randint(0, 10, len(CH))
es = lambda: [lgb.early_stopping(150, verbose=False)]
preds = {k: [] for k in ["fxcm", "fxsev", "tweedie", "mse"]}; freqs = []
for k in range(10):
    tr, va = fold != k, fold == k; t = time.time()
    dtr = lgb.Dataset(X[tr], N[tr] / AA[tr], weight=AA[tr])
    m = lgb.train({**BASE, "objective": "poisson", "metric": "poisson", "seed": 20 + k}, dtr, 4000,
                  valid_sets=[lgb.Dataset(X[va], N[va] / AA[va], weight=AA[va], reference=dtr)], callbacks=es())
    fr = m.predict(Xt); freqs.append(fr)
    Ntr, CHtr = N[tr], CH[tr]; cmv = np.where(Ntr > 0, CHtr / np.maximum(Ntr, 1), 0); pos = (Ntr > 0) & (cmv > 0); claims = Ntr > 0
    ms = lgb.train({**BASE, "objective": "gamma", "min_child_samples": 100, "num_leaves": 7, "seed": 20 + k}, lgb.Dataset(X[tr][pos], cmv[pos], weight=Ntr[pos]), 300)
    p0 = (CHtr == 0)[claims].mean(); cm_bar = CHtr.sum() / Ntr.sum()
    kk = cm_bar / np.average(ms.predict(X[tr][claims]) * (1 - p0), weights=Ntr[claims])
    preds["fxcm"].append(fr * cm_bar * AAt); preds["fxsev"].append(fr * ms.predict(Xt) * (1 - p0) * kk * AAt)
    dtr = lgb.Dataset(X[tr], CHp[tr] / AA[tr], weight=AA[tr])
    m = lgb.train({**BASE, "objective": "tweedie", "tweedie_variance_power": 1.5, "metric": "tweedie", "seed": 20 + k}, dtr, 4000,
                  valid_sets=[lgb.Dataset(X[va], CHp[va] / AA[va], weight=AA[va], reference=dtr)], callbacks=es())
    preds["tweedie"].append(m.predict(Xt) * AAt)
    dtr = lgb.Dataset(X[tr], CH[tr])
    m = lgb.train({**BASE, "objective": "regression", "metric": "rmse", "min_child_samples": 1000, "seed": 20 + k}, dtr, 4000,
                  valid_sets=[lgb.Dataset(X[va], CH[va], reference=dtr)], callbacks=es())
    preds["mse"].append(m.predict(Xt))
    print(f"pli {k} ok {time.time()-t:.0f}s", flush=True)
bag10 = {k: np.mean(v, 0) for k, v in preds.items()}; pickle.dump({"bag10": bag10, "freq10": np.mean(freqs, 0)}, open("test_preds_bag_v8.pkl", "wb"))
charge10 = np.maximum(sum(w[c] * bag10[c] for c in bag10), 0)
bag5 = pickle.load(open("test_preds_bag_v7.pkl", "rb")); charge5 = np.maximum(sum(w[c] * bag5[c] for c in bag5), 0)
v6 = pd.read_csv("submission_V6.csv"); v7 = pd.read_csv("submission_V7.csv"); assert (v6.ID.values == ids).all()
charge = (5 * v6.CHARGE.values + 5 * charge5 + 10 * charge10) / 20
freq5 = 2 * v7.FREQ.values - v6.FREQ.values            # V7 = (V6 + bag5)/2  ->  fréquence du bag5
freq = (5 * v6.FREQ.values + 5 * freq5 + 10 * np.mean(freqs, 0)) / 20
sub = pd.DataFrame({"ID": ids, "FREQ": freq, "CM": charge / (freq * AAt), "ANNEE_ASSURANCE": AAt, "CHARGE": charge})
sub.to_csv("submission_V8.csv", index=False)
print("bag10 seul : corr V6", np.corrcoef(charge10, v6.CHARGE)[0, 1].round(4), "| moy", charge10.mean().round(1))
print("NaN", sub.isna().sum().sum(), "| neg", (sub[["FREQ", "CM", "CHARGE"]] < 0).sum().sum(), "| cohérence", np.abs(sub.FREQ * sub.CM * sub.ANNEE_ASSURANCE - sub.CHARGE).max(),
      "| corr V7", np.corrcoef(sub.CHARGE, v7.CHARGE)[0, 1].round(4), "| écrit submission_V8.csv", round(time.time() - t0))
