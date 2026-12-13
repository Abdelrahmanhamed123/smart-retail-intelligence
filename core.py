"""Shared inference and mining logic used by the app, the assistant and the tests."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from mlxtend.frequent_patterns import association_rules, fpgrowth

ART = Path(__file__).parent / "artifacts"
RFM = ["Recency", "Frequency", "Monetary"]
ACTIONS = {
    "Champions": "Loyalty rewards, early access to new collections.",
    "Recent / Promising": "Welcome series and second/third-order incentive.",
    "At-Risk Regulars": "Win-back reminder with a time-limited offer.",
    "Hibernating": "Low-cost reactivation campaign; do not over-spend.",
}

def csv(name):
    return pd.read_csv(ART / f"{name}.csv")

def load():
    D = {n: csv(n) for n in ["monthly", "country", "products", "segments", "customers", "rules", "items",
                             "popular", "heatmap", "cluster_eval", "algo_compare", "recommender_eval",
                             "classifier_eval", "importance", "least_products", "cleaning_audit", "feature_sets"]}
    D["metrics"] = json.loads((ART / "metrics.json").read_text())
    D["insights"] = json.loads((ART / "insights.json").read_text())
    D["seg"] = joblib.load(ART / "segmentation.joblib")
    D["churn"] = joblib.load(ART / "churn.joblib")
    D["baskets"] = pd.read_parquet(ART / "baskets.parquet")
    D["table"] = [(frozenset(a.split(" | ")), c, conf, lift, sup) for a, c, sup, conf, lift in
                  D["rules"].itertuples(index=False)]
    return D

def segment(D, frame):
    """Segment a frame with Recency, Frequency, Monetary (same preprocessing as training)."""
    s = D["seg"]
    labels = s["kmeans"].predict(s["scaler"].transform(np.log1p(frame[RFM])))
    return [s["names"][int(i)] for i in labels]

def features(D, recency, frequency, monetary, base=None):
    """Full feature row for the churn model. Unchanged behaviour comes from `base` (a customer) or medians."""
    b = dict(base) if base is not None else dict(D["churn"]["medians"])
    items, unique = b["ItemsPerOrder"], b["UniqueProducts"]
    tenure = max(b["Tenure"], recency)
    row = dict(Recency=recency, Frequency=frequency, Monetary=monetary, AvgOrderValue=monetary / frequency,
               UniqueProducts=unique, Tenure=tenure, AvgGapDays=(tenure - recency) / max(frequency - 1, 1),
               ItemsPerOrder=items)
    return pd.DataFrame([row])[D["churn"]["features"]]

def churn_probability(D, row):
    return float(D["churn"]["model"].predict_proba(np.log1p(row[D["churn"]["features"]]))[0, 1])

def recommend(D, cart, n=5):
    """Rule-based recommendations; popular products fill any gap and are labelled as such."""
    cart, best = set(cart), {}
    for a, c, conf, lift, sup in D["table"]:
        if c not in cart and a <= cart and (c not in best or conf > best[c]["confidence"]):
            best[c] = dict(product=c, because=" + ".join(sorted(a)), confidence=conf, lift=lift,
                           support=sup, source="association rule")
    out = sorted(best.values(), key=lambda r: -r["confidence"])[:n]
    for p in D["popular"].Description:
        if len(out) >= n:
            break
        if p not in cart and p not in best:
            out.append(dict(product=p, because="popular item", confidence=None, lift=None, support=None,
                            source="popularity fallback"))
    return pd.DataFrame(out)

def mine(D, min_support, min_confidence, min_lift=1.0, scope="All countries"):
    """Run FP-Growth live on the real baskets."""
    b = D["baskets"]
    if scope == "United Kingdom":
        b = b[b.uk]
    elif scope == "International":
        b = b[~b.uk]
    elif scope == "Christmas season (Sep-Nov)":
        b = b[b.date.dt.month.isin([9, 10, 11])]
    inv, uniq = pd.factorize(b.inv)
    n = len(uniq)
    m = sparse.csc_matrix((np.ones(len(b), bool), (inv, b["item"])), shape=(n, len(D["items"])))
    keep = np.flatnonzero(np.asarray(m.sum(axis=0)).ravel() >= min_support * n)
    empty = pd.DataFrame(columns=["antecedent", "consequent", "support", "confidence", "lift"])
    if len(keep) == 0:
        return empty, 0, n
    B = pd.DataFrame(m[:, keep].toarray(), columns=D["items"].Description.to_numpy()[keep])
    fi = fpgrowth(B, min_support=min_support, use_colnames=True, max_len=3)
    if not (fi.itemsets.map(len) > 1).any():
        return empty, len(fi), n
    r = association_rules(fi, metric="confidence", min_threshold=min_confidence)
    r = r[(r.lift >= min_lift) & (r.consequents.map(len) == 1)]
    out = pd.DataFrame(dict(antecedent=r.antecedents.map(lambda s: " | ".join(sorted(s))),
                            consequent=r.consequents.map(lambda s: next(iter(s))),
                            support=r.support, confidence=r.confidence, lift=r.lift))
    return out.sort_values("lift", ascending=False), len(fi), n

def recluster(D, k, algorithm):
    X = StandardScaler().fit_transform(np.log1p(D["customers"][RFM]))
    model = KMeans(k, n_init=10, random_state=42) if algorithm == "K-Means" else AgglomerativeClustering(k)
    labels = model.fit_predict(X)
    profile = D["customers"].assign(cluster=labels).groupby("cluster").agg(
        customers=("Recency", "size"), median_recency=("Recency", "median"),
        median_frequency=("Frequency", "median"), median_monetary=("Monetary", "median")).reset_index()
    return float(silhouette_score(X, labels)), profile
