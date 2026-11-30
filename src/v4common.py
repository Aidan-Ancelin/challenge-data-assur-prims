"""V4 — socle commun : données, plis, variables département (incendies BDIFF + encodage crédibilisé hors pli)."""
import json, numpy as np, pandas as pd

ORD = {
    "fire_extinction_rates": {"Aucun feu": 0, ">85%": 1, "70-85%": 2, "50-70%": 3, "<50%": 4},
    "total_surface_2023": {"Aucun feu": 0, "<10ha": 1, "10-20ha": 2, "20-50ha": 3, "50-100ha": 4, "100-200ha": 5, ">200ha": 6},
    "total_surface_5y": {"Aucun feu": 0, "<10ha": 1, "10-20ha": 2, "20-50ha": 3, "50-100ha": 4, "100-200ha": 5, ">200ha": 6},
    "surface_over_forest": {"Absence de feu": 0, "<0.05": 1, "0.05-0.1": 2, "0.1-0.2": 3, "0.5-2": 4},
}
# valeur par défaut des départements absents des cartes (même convention que la solution gagnante)
DEFAULT = {"fire_extinction_rates": "Aucun feu", "total_surface_2023": "<10ha",
           "total_surface_5y": ">200ha", "surface_over_forest": "<0.05"}


def load():
    Ftr = pd.read_pickle("Ftr.pkl"); Fte = pd.read_pickle("Fte.pkl"); y = pd.read_csv("train_output.csv")
    cols = [c for c in Ftr.columns if c not in ("ID", "ANNEE_ASSURANCE")]
    ordbase = {c[:-5] for c in cols if c.endswith("__ord")}
    feat = [c for c in cols if not (c.endswith("__cat") and c[:-5] in ordbase)]
    X, Xt = Ftr[feat].copy(), Fte[feat].copy()
    for D in (X, Xt):
        for c in D.columns:
            if D[c].dtype == "float64":
                D[c] = D[c].astype("float32")
    d = dict(X=X, Xt=Xt, y=y, ids=Fte.ID.values, AAt=Fte.ANNEE_ASSURANCE.values.astype(float),
             AA=y.ANNEE_ASSURANCE.values, CH=y.CHARGE.values, N=np.round(y.FREQ.values * y.ANNEE_ASSURANCE.values),
             fold=np.random.RandomState(0).randint(0, 5, len(y)))
    add_dept_static(d["X"]); add_dept_static(d["Xt"])
    return d


def add_dept_static(X):
    data = json.load(open("dept_fire_data.json"))
    z = X["ZONE"].astype("Int64").astype(str).str.zfill(2)
    for name, scale in ORD.items():
        inv = {str(v).zfill(2): k for k, vs in data[name].items() for v in vs}
        X["DEP_" + name] = z.map(inv).fillna(DEFAULT[name]).map(scale).astype("float32").values
    regions = sorted(set(data["departement_to_region"].values()))
    X["DEP_region"] = z.map(data["departement_to_region"]).map({r: i for i, r in enumerate(regions)}).astype("float32").values


TE_COLS = ["ZONE", "ACTIVIT2__cat", "VOCATION__cat", "DEP_region"]


def _te_stats(keys, n, aa, k_prior):
    g = pd.DataFrame({"k": keys, "n": n, "aa": aa}).groupby("k", observed=True).sum()
    rate0 = n.sum() / aa.sum()
    return (g["n"] + k_prior * rate0) / (g["aa"] + k_prior), rate0


def add_target_encoding(X_tr, X_ap_list, N, AA, k_prior=500, inner=5, seed=1):
    """Fréquence crédibilisée par modalité : (sinistres + k·taux global) / (exposition + k).
    Lignes d'apprentissage : encodage hors pli interne (pas de fuite). Lignes à prédire : stats de tout X_tr."""
    X_tr = X_tr.copy(); out = [x.copy() for x in X_ap_list]
    inner_fold = np.random.RandomState(seed).randint(0, inner, len(X_tr))
    for c in TE_COLS:
        keys = X_tr[c].astype(str).values
        te = np.empty(len(X_tr), dtype="float32")
        for j in range(inner):
            m = inner_fold != j
            s, r0 = _te_stats(keys[m], N[m], AA[m], k_prior)
            te[~m] = pd.Series(keys[~m]).map(s).fillna(r0).values
        X_tr["TE_" + c] = te
        s, r0 = _te_stats(keys, N, AA, k_prior)
        for o in out:
            o["TE_" + c] = o[c].astype(str).map(s).fillna(r0).astype("float32").values
    return X_tr, out


BASE = dict(learning_rate=0.03, num_leaves=15, min_child_samples=300, feature_fraction=0.5,
            bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=2, max_bin=63)


def rmse(CH, p, m=slice(None)):
    return float(np.sqrt(np.mean((CH[m] - p[m]) ** 2)))
