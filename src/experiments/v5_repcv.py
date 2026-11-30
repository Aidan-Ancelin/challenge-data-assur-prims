"""Validation croisée répétée (autres découpages de plis) pour les composantes candidates du mélange final.
Usage : python3 v5_repcv.py <seed_plis> [config_tweedie_json]"""
import sys, json, pickle, time, numpy as np, lightgbm as lgb, warnings
from v4common import load, BASE, rmse
warnings.filterwarnings("ignore")
seed = int(sys.argv[1]); tw_extra = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
d = load()
X = d["X"].drop(columns=[c for c in d["X"].columns if c.startswith("DEP_")])
CH, AA, N = d["CH"], d["AA"], d["N"]; CHp = np.maximum(CH, 0)
fold = np.random.RandomState(seed).randint(0, 5, len(CH))
es = lambda: [lgb.early_stopping(150, verbose=False)]
oof = {k: np.zeros(len(CH)) for k in ["tw12", "tw12b", "mse", "fxsev", "hurdle"]}
for k in range(5):
    t = time.time(); tr, va = fold != k, fold == k
    dtr = lgb.Dataset(X[tr], CHp[tr] / AA[tr], weight=AA[tr], free_raw_data=False)
    dva = lgb.Dataset(X[va], CHp[va] / AA[va], weight=AA[va], reference=dtr)
    m = lgb.train({**BASE, "objective": "tweedie", "tweedie_variance_power": 1.2, "metric": "tweedie"}, dtr, 4000, valid_sets=[dva], callbacks=es())
    oof["tw12"][va] = m.predict(X[va]) * AA[va]
    m = lgb.train({**BASE, "objective": "tweedie", "tweedie_variance_power": 1.2, "metric": "tweedie", **tw_extra}, dtr, 4000, valid_sets=[dva], callbacks=es())
    oof["tw12b"][va] = m.predict(X[va]) * AA[va]
    dm = lgb.Dataset(X[tr], CH[tr])
    m = lgb.train({**BASE, "objective": "regression", "metric": "rmse", "min_child_samples": 1000}, dm, 4000, valid_sets=[lgb.Dataset(X[va], CH[va], reference=dm)], callbacks=es())
    oof["mse"][va] = m.predict(X[va])
    dp = lgb.Dataset(X[tr], N[tr] / AA[tr], weight=AA[tr])
    m = lgb.train({**BASE, "objective": "poisson", "metric": "poisson"}, dp, 4000, valid_sets=[lgb.Dataset(X[va], N[va] / AA[va], weight=AA[va], reference=dp)], callbacks=es())
    fr = m.predict(X[va])
    Ntr, CHtr = N[tr], CH[tr]; cmv = np.where(Ntr > 0, CHtr / np.maximum(Ntr, 1), 0); pos = (Ntr > 0) & (cmv > 0); claims = Ntr > 0
    ms = lgb.train({**BASE, "objective": "gamma", "min_child_samples": 100, "num_leaves": 7}, lgb.Dataset(X[tr][pos], cmv[pos], weight=Ntr[pos]), 300)
    p0 = (CHtr == 0)[claims].mean(); cm_bar = CHtr.sum() / Ntr.sum()
    kk = cm_bar / np.average(ms.predict(X[tr][claims]) * (1 - p0), weights=Ntr[claims])
    oof["fxsev"][va] = fr * ms.predict(X[va]) * (1 - p0) * kk * AA[va]
    Xh_tr, Xh_va = X[tr].copy(), X[va].copy(); Xh_tr["logAA"], Xh_va["logAA"] = np.log(AA[tr]), np.log(AA[va])
    db = lgb.Dataset(Xh_tr, (CH[tr] > 0).astype(int))
    m = lgb.train({**BASE, "objective": "binary", "metric": "binary_logloss"}, db, 4000, valid_sets=[lgb.Dataset(Xh_va, (CH[va] > 0).astype(int), reference=db)], callbacks=es())
    posh = CH[tr] > 0
    ms = lgb.train({**BASE, "objective": "gamma", "min_child_samples": 100, "num_leaves": 7}, lgb.Dataset(Xh_tr[posh], CH[tr][posh]), 300)
    kh = CH[tr][posh].mean() / ms.predict(Xh_tr[posh]).mean()
    oof["hurdle"][va] = m.predict(Xh_va) * ms.predict(Xh_va) * kh
    print(f"[rep{seed}] pli {k} {time.time()-t:.0f}s", {kk_: round(rmse(CH, v, va), 1) for kk_, v in oof.items()}, "zero", round(rmse(CH, np.zeros(len(CH)), va), 1), flush=True)
pickle.dump({"oof": oof, "fold": fold, "tw_extra": tw_extra}, open(f"v5_rep{seed}.pkl", "wb"))
print(f"[rep{seed}] RMSE :", {k: round(rmse(CH, v), 2) for k, v in oof.items()}, flush=True)
