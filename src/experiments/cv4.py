"""V3 suite : exploration de la puissance Tweedie (1,1-1,3), taux d'apprentissage lent, moyenne de graines.
Variables d'origine (les variables métier n'apportaient rien). Mêmes plis que V1/V2."""
import pandas as pd, numpy as np, lightgbm as lgb, time, json, warnings
warnings.filterwarnings("ignore")
Ftr = pd.read_pickle("Ftr.pkl"); y = pd.read_csv("train_output.csv")
cols = [c for c in Ftr.columns if c not in ("ID", "ANNEE_ASSURANCE")]
ordbase = {c[:-5] for c in cols if c.endswith("__ord")}
feat = [c for c in cols if not (c.endswith("__cat") and c[:-5] in ordbase)]
X = Ftr[feat]; del Ftr
AA = y.ANNEE_ASSURANCE.values; CH = y.CHARGE.values; CHp = np.maximum(CH, 0)
fold = np.random.RandomState(0).randint(0, 5, len(y))
base = dict(num_leaves=15, min_child_samples=300, feature_fraction=0.5, bagging_fraction=0.8,
            bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=2, max_bin=63)
variants = {  # nom: (puissance, taux, graines)
    "tw11": (1.1, 0.03, [0]), "tw12": (1.2, 0.03, [0]), "tw13": (1.3, 0.03, [0]),
    "tw12_slow": (1.2, 0.01, [0]), "tw13_slow": (1.3, 0.01, [0]),
    "tw13_3seeds": (1.3, 0.03, [1, 2, 3]),
}
oof = {k: np.zeros(len(y)) for k in variants}; iters = {k: [] for k in variants}
rmse = lambda p, m=slice(None): float(np.sqrt(np.mean((CH[m] - p[m]) ** 2)))
for k in range(5):
    t = time.time(); tr, va = fold != k, fold == k
    dtr = lgb.Dataset(X[tr], CHp[tr] / AA[tr], weight=AA[tr], free_raw_data=False)
    dva = lgb.Dataset(X[va], CHp[va] / AA[va], weight=AA[va], reference=dtr)
    for name, (pw, lr, seeds) in variants.items():
        preds = []
        for s in seeds:
            m = lgb.train({**base, "objective": "tweedie", "tweedie_variance_power": pw, "metric": "tweedie",
                           "learning_rate": lr, "seed": s}, dtr, 6000, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(int(300 * 0.03 / lr), verbose=False)])
            preds.append(m.predict(X[va]) * AA[va]); iters[name].append(m.best_iteration)
        oof[name][va] = np.mean(preds, 0)
    print(f"pli {k} {time.time()-t:.0f}s", {c: round(rmse(oof[c], va), 1) for c in variants}, flush=True)
pd.DataFrame(oof).assign(fold=fold).to_pickle("oof_v4.pkl")
res = {c: rmse(oof[c]) for c in variants}
print(json.dumps(res, indent=1)); print("iters", iters)
json.dump({"res": res, "iters": iters}, open("cv4_results.json", "w"))
