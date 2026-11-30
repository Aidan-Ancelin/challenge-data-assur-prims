"""V3 : nouvelles variables + variantes (Tweedie p, écrêtement du coût) sur les mêmes plis que V1/V2."""
import pandas as pd, numpy as np, lightgbm as lgb, time, json, warnings
from scipy.optimize import nnls
warnings.filterwarnings("ignore")

def add_features(F):
    num = lambda pre, excl=(): [c for c in F.columns if c.startswith(pre) and "__" not in c
                                and pd.api.types.is_numeric_dtype(F[c]) and c not in excl]
    kap, surf, bat = num("KAPITAL"), num("SURFACE"), num("NBBAT")
    new = pd.DataFrame(index=F.index)
    new["KAP_total"] = F[kap].fillna(0).sum(1)
    new["KAP_nb_garanties"] = (F[kap].fillna(0) > 0).sum(1)
    new["SURF_total"] = F[surf].fillna(0).sum(1)
    new["NBBAT_total"] = F[bat].fillna(0).sum(1)
    new["KAP_par_m2"] = new.KAP_total / (new.SURF_total + 1)
    new["KAP_par_bat"] = new.KAP_total / (new.NBBAT_total + 1)
    new["SURF_par_bat"] = new.SURF_total / (new.NBBAT_total + 1)
    new["KAP32_part"] = F["KAPITAL32"].fillna(0) / (new.KAP_total + 1)
    new["SIN_par_an"] = F["NBSINSTRT"].fillna(0) / (F["ANCIENNETE"].fillna(0) + 1)
    new["SIN_total"] = F["NBSINSTRT"].fillna(0) + F["NBSINCONJ"].fillna(0)
    return pd.concat([F, new.astype("float32")], axis=1), list(new.columns)

if __name__ == "__main__":
    Ftr = pd.read_pickle("Ftr.pkl"); y = pd.read_csv("train_output.csv")
    cols = [c for c in Ftr.columns if c not in ("ID", "ANNEE_ASSURANCE")]
    ordbase = {c[:-5] for c in cols if c.endswith("__ord")}
    feat = [c for c in cols if not (c.endswith("__cat") and c[:-5] in ordbase)]
    X, newf = add_features(Ftr[feat]); del Ftr
    for c in X.columns:
        if X[c].dtype == "float64": X[c] = X[c].astype("float32")
    feat = list(X.columns)
    AA = y.ANNEE_ASSURANCE.values; CH = y.CHARGE.values; N = np.round(y.FREQ.values * AA)
    CHp = np.maximum(CH, 0); cmv = np.where(N > 0, CH / np.maximum(N, 1), 0)
    print("features", len(feat), "dont nouvelles", len(newf), flush=True)
    fold = np.random.RandomState(0).randint(0, 5, len(y))   # mêmes plis que V1/V2
    base = dict(learning_rate=0.03, num_leaves=15, min_child_samples=300, feature_fraction=0.5,
                bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=2, max_bin=63)
    es = lambda p=150: [lgb.early_stopping(p, verbose=False)]
    comps = ["fxcm", "fxsev", "fxsev_cap95", "fxsev_cap99", "tw13", "tw15", "tw17", "mse"]
    oof = {k: np.zeros(len(y)) for k in comps + ["freq"]}
    iters = {k: [] for k in ["freq", "tw13", "tw15", "tw17", "mse"]}
    rmse = lambda p, m=slice(None): float(np.sqrt(np.mean((CH[m] - p[m]) ** 2)))
    sev_par = {**base, "objective": "gamma", "min_child_samples": 100, "num_leaves": 7}

    def sev_model(tr, va, cap=None):
        pos = tr & (N > 0) & (cmv > 0)
        tgt = cmv if cap is None else np.minimum(cmv, cap)
        ms = lgb.train(sev_par, lgb.Dataset(X[pos], tgt[pos], weight=N[pos]), 300)
        claims = tr & (N > 0)
        p0 = (CH[tr] == 0)[N[tr] > 0].mean()
        target_mean = (np.minimum(CH[claims] / N[claims], cap) * N[claims]).sum() / N[claims].sum() if cap else CH[tr].sum() / N[tr].sum()
        k = target_mean / np.average(ms.predict(X[claims]) * (1 - p0), weights=N[claims])
        sev = ms.predict(X[va]) * (1 - p0) * k
        if cap is not None:   # sur-crête redistribuée uniformément sur tous les sinistres
            excess = (np.maximum(CH[claims] / N[claims] - cap, 0) * N[claims]).sum() / N[claims].sum()
            sev = sev + excess
        return sev

    for k in range(5):
        t = time.time(); tr, va = fold != k, fold == k
        dtr = lgb.Dataset(X[tr], N[tr] / AA[tr], weight=AA[tr], free_raw_data=False)
        m = lgb.train({**base, "objective": "poisson", "metric": "poisson"}, dtr, 4000,
                      valid_sets=[lgb.Dataset(X[va], N[va] / AA[va], weight=AA[va], reference=dtr)], callbacks=es())
        fr = m.predict(X[va]); oof["freq"][va] = fr; iters["freq"].append(m.best_iteration)
        cm_bar = CH[tr].sum() / N[tr].sum()
        oof["fxcm"][va] = fr * cm_bar * AA[va]
        oof["fxsev"][va] = fr * sev_model(tr, va) * AA[va]
        q95, q99 = np.quantile(cmv[tr & (N > 0)], [0.95, 0.99])
        oof["fxsev_cap95"][va] = fr * sev_model(tr, va, q95) * AA[va]
        oof["fxsev_cap99"][va] = fr * sev_model(tr, va, q99) * AA[va]
        dtw = lgb.Dataset(X[tr], CHp[tr] / AA[tr], weight=AA[tr], free_raw_data=False)
        for name, pw in [("tw13", 1.3), ("tw15", 1.5), ("tw17", 1.7)]:
            m = lgb.train({**base, "objective": "tweedie", "tweedie_variance_power": pw, "metric": "tweedie"}, dtw, 4000,
                          valid_sets=[lgb.Dataset(X[va], CHp[va] / AA[va], weight=AA[va], reference=dtw)], callbacks=es(300))
            oof[name][va] = m.predict(X[va]) * AA[va]; iters[name].append(m.best_iteration)
        dm = lgb.Dataset(X[tr], CH[tr])
        m = lgb.train({**base, "objective": "regression", "metric": "rmse", "min_child_samples": 1000}, dm, 4000,
                      valid_sets=[lgb.Dataset(X[va], CH[va], reference=dm)], callbacks=es())
        oof["mse"][va] = m.predict(X[va]); iters["mse"].append(m.best_iteration)
        print(f"pli {k} {time.time()-t:.0f}s", {c: round(rmse(oof[c], va), 1) for c in comps},
              "zero", round(rmse(np.zeros(len(y)), va), 1), {kk: v[-1] for kk, v in iters.items()}, flush=True)

    pd.DataFrame(oof).assign(fold=fold).to_pickle("oof_v3.pkl")
    res = {c: rmse(oof[c]) for c in comps}

    def honest(cs):
        P = np.column_stack([oof[c] for c in cs]); p = np.zeros(len(y))
        for k in range(5):
            w, _ = nnls(P[fold != k], CH[fold != k]); p[fold == k] = P[fold == k] @ w
        return rmse(p), nnls(P, CH)[0].round(3).tolist()
    sets = {"V2_equiv": ["fxcm", "fxsev", "tw15", "mse"], "all": comps,
            "cap95": ["fxcm", "fxsev_cap95", "tw15", "mse"], "cap99": ["fxcm", "fxsev_cap99", "tw15", "mse"],
            "tw_all": ["fxcm", "fxsev", "tw13", "tw15", "tw17", "mse"]}
    blends = {n: honest(cs) for n, cs in sets.items()}
    print(json.dumps(res, indent=1)); print(json.dumps(blends, indent=1)); print("iters", iters)
    json.dump({"res": res, "blends": blends, "iters": iters, "new_features": newf}, open("cv3_results.json", "w"))
