"""Réglage ciblé des hyperparamètres du Tweedie 1,2 (variables d'origine, mêmes plis), une variation à la fois."""
import pickle, time, numpy as np, lightgbm as lgb, warnings
from v4common import load, BASE, rmse
warnings.filterwarnings("ignore")
d = load()
X = d["X"].drop(columns=[c for c in d["X"].columns if c.startswith("DEP_")])   # variables d'origine (meilleures pour tw12)
CH, AA, fold = d["CH"], d["AA"], d["fold"]; CHp = np.maximum(CH, 0)
configs = {
    "leaves7": {"num_leaves": 7}, "leaves31": {"num_leaves": 31},
    "mcs100": {"min_child_samples": 100}, "mcs1000": {"min_child_samples": 1000},
    "ff03": {"feature_fraction": 0.3}, "ff08": {"feature_fraction": 0.8},
    "l2_100": {"lambda_l2": 100}, "depth4_leaves15": {"max_depth": 4},
}
res = {}
for name, over in configs.items():
    t = time.time(); oof = np.zeros(len(CH)); its = []
    for k in range(5):
        tr, va = fold != k, fold == k
        dtr = lgb.Dataset(X[tr], CHp[tr] / AA[tr], weight=AA[tr])
        m = lgb.train({**BASE, **over, "objective": "tweedie", "tweedie_variance_power": 1.2, "metric": "tweedie"}, dtr, 4000,
                      valid_sets=[lgb.Dataset(X[va], CHp[va] / AA[va], weight=AA[va], reference=dtr)],
                      callbacks=[lgb.early_stopping(150, verbose=False)])
        oof[va] = m.predict(X[va]) * AA[va]; its.append(m.best_iteration)
    res[name] = {"rmse": rmse(CH, oof), "per_fold": [rmse(CH, oof, fold == k) for k in range(5)], "iters": its, "oof": oof}
    print(f"[tune] {name} {time.time()-t:.0f}s RMSE {res[name]['rmse']:.2f} plis {[round(x,1) for x in res[name]['per_fold']]} iters {its}", flush=True)
    pickle.dump(res, open("v4_tune.pkl", "wb"))
