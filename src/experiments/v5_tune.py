"""V5 : derniers leviers sur le Tweedie 1,2 (variables d'origine, mêmes plis) — une variation à la fois.
- lissage des catégories (cat_smooth / min_data_per_group)
- extra_trees (seuils aléatoires : réduit la variance)
- histogrammes plus fins (max_bin 255)
- formulation offset log(AA) au lieu de cible CHARGE/AA pondérée
- sélection des 120 / 200 variables les plus importantes
- combinaison feature_fraction 0,3 + lissage des catégories"""
import pickle, time, sys, numpy as np, lightgbm as lgb, warnings
from v4common import load, BASE, rmse
warnings.filterwarnings("ignore")
d = load()
X = d["X"].drop(columns=[c for c in d["X"].columns if c.startswith("DEP_")])
CH, AA, fold = d["CH"], d["AA"], d["fold"]; CHp = np.maximum(CH, 0)
TW = {"objective": "tweedie", "tweedie_variance_power": 1.2, "metric": "tweedie"}

def cv(params, cols=None, offset=False):
    Xc = X if cols is None else X[cols]; oof = np.zeros(len(CH)); its = []
    for k in range(5):
        tr, va = fold != k, fold == k
        if offset:
            dtr = lgb.Dataset(Xc[tr], CHp[tr], init_score=np.log(AA[tr]))
            dva = lgb.Dataset(Xc[va], CHp[va], init_score=np.log(AA[va]), reference=dtr)
        else:
            dtr = lgb.Dataset(Xc[tr], CHp[tr] / AA[tr], weight=AA[tr])
            dva = lgb.Dataset(Xc[va], CHp[va] / AA[va], weight=AA[va], reference=dtr)
        m = lgb.train({**BASE, **TW, **params}, dtr, 4000, valid_sets=[dva], callbacks=[lgb.early_stopping(150, verbose=False)])
        oof[va] = (np.exp(m.predict(Xc[va], raw_score=True)) if offset else m.predict(Xc[va])) * AA[va]
        its.append(m.best_iteration)
    return oof, its

# importance moyenne (gain) du Tweedie de référence, pour la sélection de variables
imp = np.zeros(X.shape[1])
for k in range(5):
    tr = fold != k
    m = lgb.train({**BASE, **TW}, lgb.Dataset(X[tr], CHp[tr] / AA[tr], weight=AA[tr]), 150)
    imp += m.feature_importance("gain")
order = np.argsort(-imp); top = lambda n: list(X.columns[order[:n]])
print("[v5] variables à importance nulle :", int((imp == 0).sum()), "/", X.shape[1], flush=True)

configs = {
    "cat_smooth": ({"cat_smooth": 50, "min_data_per_group": 200, "cat_l2": 50}, None, False),
    "extra_trees": ({"extra_trees": True}, None, False),
    "maxbin255": ({"max_bin": 255}, None, False),
    "offset": ({}, None, True),
    "top120": ({}, top(120), False),
    "top200": ({}, top(200), False),
    "ff03_catsmooth": ({"feature_fraction": 0.3, "cat_smooth": 50, "min_data_per_group": 200, "cat_l2": 50}, None, False),
    "ff03_extra": ({"feature_fraction": 0.3, "extra_trees": True}, None, False),
}
res = {}
for name, (p, cols, off) in configs.items():
    t = time.time(); oof, its = cv(p, cols, off)
    res[name] = {"rmse": rmse(CH, oof), "per_fold": [rmse(CH, oof, fold == k) for k in range(5)], "iters": its, "oof": oof, "cols": cols, "params": p, "offset": off}
    print(f"[v5] {name:15s} {time.time()-t:.0f}s RMSE {res[name]['rmse']:.2f} plis {[round(x,1) for x in res[name]['per_fold']]} iters {its}", flush=True)
    pickle.dump(res, open("v5_tune.pkl", "wb"))
pickle.dump({"imp": imp, "cols": list(X.columns)}, open("v5_importance.pkl", "wb"))
