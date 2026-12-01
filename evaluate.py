"""Evaluate the claim model on policies it has not seen, and write outputs/*.csv.

Everything that learns from the target (bins, feature selection, resampling, the product rule) is fitted on the
training folds only. 5 folds, repeated 3 times.

    python evaluate.py        (about a minute, Python 3.11 with requirements.txt)
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

import train_model as T

warnings.simplefilter("ignore")
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
REMOVED = ["support_interactions", "channel", "person_age"]
NUM = ["reward", "customer_score", "revenue", "trip_length", "person_age", "support_interactions"]
CAT = ["person_gender", "entity_type", "agent_id", "product_id", "location", "channel"]
REPEATS, SHARE = 3, 0.20


def elastic_net():
    return Pipeline([("smote", SMOTE(random_state=42)),
                     ("clf", LogisticRegression(solver="saga", penalty="elasticnet", C=0.1, l1_ratio=0.75, max_iter=1000, random_state=42))])


def woe(Xa, ya, Xb):
    w, num, cat = T.build_woe_features(Xa, ya)
    iv = {f: b.binning_table.build()["IV"].iloc[-1] for f, b in {**num, **cat}.items()}
    cols = [f"{f}_woe" for f in iv if iv[f] >= 0.02 and f not in REMOVED]
    return w[cols], T.transform_woe(Xb, num, cat)[cols]


def top(y, p, share=SHARE):
    return y[np.argsort(-p, kind="stable")[:int(round(share * len(y)))]]


df = pd.read_csv(ROOT / "data" / "insurance_train.csv")
y, X = df.claim_status, df.drop(columns="claim_status")
Y = y.to_numpy()
leaky, _ = woe(X, y, X)
codes = X[NUM].assign(**{c: pd.factorize(X[c])[0] for c in CAT})

NAMES = ["Product claim rate (no model)", "Logistic regression", "Elastic Net + SMOTE", "Gradient boosting", "Elastic Net + SMOTE, bins fitted on all rows"]
P = {n: np.zeros((REPEATS, len(Y))) for n in NAMES}
for s in range(REPEATS):
    noise = np.random.default_rng(s).random(len(Y)) * 1e-9  # random order inside a product
    for a, b in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
        Xa, Xb, ya = X.iloc[a], X.iloc[b], y.iloc[a]
        wa, wb = woe(Xa, ya, Xb)
        P[NAMES[0]][s, b] = Xb.product_id.map(ya.groupby(Xa.product_id).mean()).fillna(0).to_numpy() + noise[b]
        P[NAMES[1]][s, b] = LogisticRegression(C=0.1, max_iter=1000).fit(wa, ya).predict_proba(wb)[:, 1]
        P[NAMES[2]][s, b] = elastic_net().fit(wa, ya).predict_proba(wb)[:, 1]
        P[NAMES[3]][s, b] = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=200, random_state=0).fit(codes.iloc[a], ya).predict_proba(codes.iloc[b])[:, 1]
        P[NAMES[4]][s, b] = elastic_net().fit(leaky.iloc[a], ya).predict_proba(leaky.iloc[b])[:, 1]

rows = [{"model": "At random", "auc": 0.5, "claims_found_top20": SHARE, "claim_rate_top20": Y.mean(), "average_prediction": np.nan}]
for n, M in P.items():
    rows.append({"model": n, "auc": np.mean([roc_auc_score(Y, p) for p in M]), "claims_found_top20": np.mean([top(Y, p).sum() / Y.sum() for p in M]),
                 "claim_rate_top20": np.mean([top(Y, p).mean() for p in M]), "average_prediction": M.mean()})
res = pd.DataFrame(rows).round(4)
res.to_csv(OUT / "evaluation.csv", index=False)
print(res.to_string(index=False), f"\n\nclaim rate {Y.mean():.4f}, claims {Y.sum()}, policies {len(Y):,}")

# is the model really better than the product rule? resample policies, keep both rankings
rng, diff = np.random.default_rng(1), []
rule, model = P[NAMES[0]][0], P[NAMES[1]][0]
for _ in range(2000):
    i = rng.integers(0, len(Y), len(Y))
    diff.append((top(Y[i], model[i]).sum() - top(Y[i], rule[i]).sum()) / Y[i].sum())
print("extra claims found by the model vs the product rule (95% range):", np.percentile(diff, [2.5, 50, 97.5]).round(4))

# is logistic regression's probability usable? compare predicted and actual by tenth
p = P[NAMES[1]].mean(0)
cal = pd.DataFrame({"tenth": pd.qcut(pd.Series(p).rank(method="first"), 10, labels=range(1, 11)), "predicted": p, "actual": Y}).groupby("tenth", observed=True).mean()
cal.to_csv(OUT / "calibration.csv")
print("\n", cal.round(4))

# the report's own cost rule: a missed claim costs 3 x revenue, a wrong flag costs 0.5 x revenue
rev, q = X.revenue.to_numpy(), P[NAMES[2]]
cost = lambda t: np.mean([3 * rev[(Y == 1) & (s < t)].sum() + 0.5 * rev[(Y == 0) & (s >= t)].sum() for s in q])
found = lambda t: np.mean([recall_score(Y, s >= t) for s in q])
costs = pd.DataFrame([{"rule": n, "threshold": t, "cost": cost(t), "claims_found": found(t)} for n, t in
                      (("Flag everyone", 0.0), ("Threshold 0.50", 0.5), ("Threshold 0.58 (Youden)", 0.58), ("Threshold 0.93 (cost-based)", 0.93), ("Flag nobody", 1.01))])
costs.round(4).to_csv(OUT / "cost_rule.csv", index=False)
print("\n", costs.round(3).to_string(index=False))

seg = []
for c in ("agent_id", "product_id", "location", "person_gender", "entity_type"):
    g = df.groupby(c).claim_status.agg(policies="size", claims="sum").reset_index().rename(columns={c: "value"})
    seg.append(g.assign(field=c, claim_rate=g.claims / g.policies, share_of_policies=g.policies / len(df), share_of_claims=g.claims / Y.sum()).sort_values("claims", ascending=False).head(8))
seg = pd.concat(seg).round(4)
seg.to_csv(OUT / "segments.csv", index=False)
print("\n", seg.groupby("field").head(4).to_string(index=False))
print("\nagent_id and entity_a carry the same information:", df.groupby("agent_id").entity_a.nunique().max() == 1 and df.groupby("entity_a").agent_id.nunique().max() == 1)
print("policies with negative revenue:", int((rev < 0).sum()), "| trips over a year:", int((X.trip_length > 365).sum()))
for f in ("agent_id", "product_id"):
    g = df.groupby(["agent_id", "product_id"]).claim_status.agg(["size", "sum"])
print("\nproducts of agent 5:\n", g.loc["agt_0005"].assign(rate=lambda z: z["sum"] / z["size"]).round(3))
