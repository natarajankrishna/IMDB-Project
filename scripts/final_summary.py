"""
Final summary -- the figures behind the chart readings on the site's method tabs
================================================================================
 1. the EDA tab readings                     (rating distribution, summary table, correlations, missing data, directors)
 2. the Clustering and PCA tab readings      (cluster profiles, silhouette by cluster, component loadings)
 3. the Naive Bayes / Decision Tree / AdaBoost chart readings (class profiles, tree rules, depth curve, stump weights)

(The ten Q&A answers and the Conclusions charts are produced by qa_and_conclusion_charts.py.)

Nothing here trains a new "final" model; it re-derives numbers from the saved data files and re-uses the same
settings and random seeds as the earlier scripts. Each section is wrapped so one failure cannot stop the rest.

Run order: after imdb_pipeline.py, clustering.py, pca.py, naive_bayes.py, decision_trees.py, regression.py, adaboost.py

HOW TO RUN:
    pip install pandas numpy scikit-learn scipy matplotlib seaborn
    python final_summary.py        (about 2-3 minutes; the AdaBoost refits take the longest)

OUTPUT: everything printed is also saved to output/data/final_summary.txt
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples, adjusted_rand_score
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import AdaBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

warnings.filterwarnings("ignore")

DATA_DIR = "output/data"
CHARTS_DIR = "output/charts"
os.makedirs(CHARTS_DIR, exist_ok=True)
RANDOM_STATE = 42
LABEL_COL = "rating_class"
CLASS_ORDER = ["Low", "Medium", "High"]
UNSUP_FEATURES = ["averageRating", "numVotes_log", "runtimeMinutes", "startYear", "num_genres", "region_count"]
GOLD, SLATE, RED = "#C9A05C", "#9CA3AF", "#A8442E"
sns.set_theme(style="whitegrid", font_scale=1.0)

LOG = []


def say(text=""):
    print(text)
    LOG.append(str(text))


def section(title):
    say("\n" + "=" * 8 + f" {title} " + "=" * 8)


def show(df, **kw):
    say(df.to_string(**kw))


def safe(fn):
    def wrapper(*a, **k):
        try:
            return fn(*a, **k)
        except Exception as e:                         # keep going; report which part failed
            say(f"\n!! SECTION '{fn.__name__}' FAILED: {type(e).__name__}: {e}")
    return wrapper


def load_json(name):
    p = f"{DATA_DIR}/{name}"
    return json.load(open(p)) if os.path.exists(p) else None


def load_clean():
    clean = pd.read_csv(f"{DATA_DIR}/clean_movies.csv")
    akas = pd.read_csv(f"{DATA_DIR}/akas_region_counts.csv")
    clean = clean.merge(akas, on="tconst", how="left")
    clean["region_count"] = clean["region_count"].fillna(0)
    clean["numVotes_log"] = np.log1p(clean["numVotes"])
    clean["is_franchise_heuristic"] = clean["is_franchise_heuristic"].astype(str).str.lower().eq("true")
    return clean


# ============================================================
# 2. EDA TAB READINGS
# ============================================================
@safe
def eda_readings(clean):
    section("EDA: summary statistics table (cleaned data)")
    cols = {"averageRating": "Average rating", "numVotes": "Number of votes", "runtimeMinutes": "Runtime (min)",
            "startYear": "Release year", "num_genres": "Number of genres"}
    s = clean[list(cols)].agg(["mean", "std", "min", "max"]).T
    s.index = [cols[c] for c in s.index]
    show(s.round(2))
    say(f"Rows in cleaned data: {len(clean):,}")

    section("EDA: rating distribution")
    r = clean["averageRating"]
    say(f"mean {r.mean():.3f} | median {r.median():.2f} | sd {r.std():.3f} | skew {stats.skew(r):.3f} | min {r.min()} | max {r.max()}")
    b = pd.cut(r, [0, 4, 5, 6, 7, 8, 10.01], right=False, labels=["<4", "4-4.9", "5-5.9", "6-6.9", "7-7.9", "8+"])
    show((b.value_counts(normalize=True).sort_index() * 100).round(1).to_frame("percent_of_films"))
    say(f"most common rating value (rounded to 0.1): {r.round(1).mode().iloc[0]}")

    section("EDA: correlations among numeric columns")
    c = clean[["averageRating", "numVotes", "runtimeMinutes", "startYear", "num_genres"]].corr()
    show(c.round(2))
    off = c.where(~np.eye(len(c), dtype=bool)).abs().unstack().dropna().sort_values(ascending=False)
    say(f"Strongest pair: {off.index[0]} = {c.loc[off.index[0][0], off.index[0][1]]:.2f}")

    section("EDA: missing data in the RAW merged table")
    p = f"{DATA_DIR}/raw_merged.csv"
    if os.path.exists(p):
        raw = pd.read_csv(p)
        say(f"Rows in raw merged data: {len(raw):,}  ->  rows after cleaning: {len(clean):,}")
        m = raw.isna().sum()
        show(m[m > 0].sort_values(ascending=False).to_frame("missing_values"))
        say("(share of raw rows missing) " + ", ".join(f"{k}: {v / len(raw):.1%}" for k, v in m[m > 0].items()))
    else:
        say("raw_merged.csv not found.")

    section("EDA: director filmography size vs mean rating")
    p = f"{DATA_DIR}/director_info.csv"
    if os.path.exists(p):
        d = pd.read_csv(p).merge(clean[["tconst", "averageRating"]], on="tconst").dropna(subset=["director"])
        dd = d.groupby("director").agg(films=("tconst", "count"), mean_rating=("averageRating", "mean"))
        dd = dd[dd["films"] >= 3]
        say(f"Directors with at least 3 films in the dataset: {len(dd):,}; most films by one director: {dd['films'].max()}")
        say(f"Spearman correlation, films vs mean rating: {stats.spearmanr(dd['films'], dd['mean_rating'])[0]:.3f}")
        band = pd.cut(dd["films"], [2, 4, 9, 1000], labels=["3-4 films", "5-9 films", "10+ films"])
        show(dd.groupby(band, observed=True)["mean_rating"].agg(["count", "mean"]).round(3))


# ============================================================
# 3. CLUSTERING + PCA READINGS
# ============================================================
@safe
def cluster_readings():
    section("Clustering: what the groups look like (same 1,000-film sample and seeds as clustering.py)")
    feats = pd.read_csv(f"{DATA_DIR}/unsupervised_features.csv")
    sample = feats.sample(n=min(1000, len(feats)), random_state=RANDOM_STATE)
    X = StandardScaler().fit_transform(sample[UNSUP_FEATURES].values)
    km2 = KMeans(n_clusters=2, random_state=RANDOM_STATE, n_init=10).fit(X)
    h2 = AgglomerativeClustering(n_clusters=2, linkage="average", **_cosine()).fit(X)
    say(f"Check: ARI between k-means and hierarchical at k=2 = {adjusted_rand_score(km2.labels_, h2.labels_):.4f} (should be 0.5043 if the run is identical)")
    sil = silhouette_samples(X, km2.labels_)
    prof = sample[UNSUP_FEATURES].groupby(km2.labels_).mean().round(2)
    prof["n_films"] = np.bincount(km2.labels_)
    prof["avg_silhouette"] = [sil[km2.labels_ == i].mean().round(3) for i in range(2)]
    prof["share_negative_silhouette"] = [(sil[km2.labels_ == i] < 0).mean().round(3) for i in range(2)]
    say("k-means, k=2 cluster profiles (original units):")
    show(prof.T)
    pca = PCA(n_components=2).fit(X)
    Z = pca.transform(X)
    for i in range(2):
        say(f"  cluster {i} centre on PC1/PC2: ({Z[km2.labels_ == i, 0].mean():.2f}, {Z[km2.labels_ == i, 1].mean():.2f}); "
            f"spread (sd) on PC1: {Z[km2.labels_ == i, 0].std():.2f}")
    h5 = AgglomerativeClustering(n_clusters=5, linkage="average", **_cosine()).fit(X)
    p5 = sample[UNSUP_FEATURES].groupby(h5.labels_).mean().round(2)
    p5["n_films"] = np.bincount(h5.labels_)
    say("Hierarchical clustering (cosine), 5 groups - profiles in original units:")
    show(p5)


def _cosine():
    """scikit-learn renamed 'affinity' to 'metric' in 1.2; support both."""
    try:
        AgglomerativeClustering(metric="cosine")
        return {"metric": "cosine"}
    except TypeError:
        return {"affinity": "cosine"}


@safe
def pca_readings():
    section("PCA: loadings on the full prepared dataset")
    feats = pd.read_csv(f"{DATA_DIR}/unsupervised_features.csv")
    Xs = StandardScaler().fit_transform(feats[UNSUP_FEATURES].values)
    pca = PCA(n_components=6).fit(Xs)
    say("Explained variance (%): " + ", ".join(f"PC{i + 1} {v * 100:.1f}" for i, v in enumerate(pca.explained_variance_ratio_)))
    load = pd.DataFrame(pca.components_[:3].T * np.sqrt(pca.explained_variance_[:3]), index=UNSUP_FEATURES, columns=["PC1", "PC2", "PC3"])
    say("Loadings (correlation of each original variable with each component):")
    show(load.round(2))
    scores = pca.transform(Xs)[:, :2]
    if "era" in feats.columns:
        e = pd.DataFrame(scores, columns=["PC1", "PC2"]).assign(era=feats["era"].values).groupby("era").agg(["mean", "std"]).round(2)
        say("Mean position of each era on PC1/PC2:")
        show(e)


# ============================================================
# 4. NB / DT / ADABOOST CHART READINGS
# ============================================================
def load_split():
    tr = pd.read_csv(f"{DATA_DIR}/train_set.csv")
    te = pd.read_csv(f"{DATA_DIR}/test_set.csv")
    cols = [c for c in tr.columns if c not in ("tconst", LABEL_COL)]
    return tr, te, cols


@safe
def nb_readings():
    section("Naive Bayes: average (0-1 scaled) feature value by rating class, training set")
    tr, te, cols = load_split()
    sc = MinMaxScaler().fit(tr[cols])
    means = pd.DataFrame(sc.transform(tr[cols]), columns=cols).groupby(tr[LABEL_COL].values).mean().loc[CLASS_ORDER].T
    means["spread"] = means.max(axis=1) - means.min(axis=1)
    show(means.sort_values("spread", ascending=False).head(10).round(3))


@safe
def dt_readings():
    section("Decision trees: root questions, rules, and the depth curve")
    tr, te, cols = load_split()
    Xtr, ytr, Xte, yte = tr[cols], tr[LABEL_COL], te[cols], te[LABEL_COL]
    cfg = [("Tree 1 (gini, depth 3)", dict(criterion="gini", max_depth=3)),
           ("Tree 2 (entropy, depth 3)", dict(criterion="entropy", max_depth=3)),
           ("Tree 3 (gini, depth 5, min 500/leaf)", dict(criterion="gini", max_depth=5, min_samples_leaf=500))]
    for name, p in cfg:
        t = DecisionTreeClassifier(random_state=RANDOM_STATE, **p).fit(Xtr, ytr)
        tree = t.tree_
        root = f"{cols[tree.feature[0]]} <= {tree.threshold[0]:.3f}"
        l, r = tree.children_left[0], tree.children_right[0]
        kids = []
        for k in (l, r):
            kids.append(f"{cols[tree.feature[k]]} <= {tree.threshold[k]:.3f}" if tree.feature[k] >= 0 else "leaf")
        used = sorted({cols[i] for i in tree.feature if i >= 0})
        say(f"{name}: root = [{root}]; second level = [{kids[0]}] (yes) / [{kids[1]}] (no); features used: {used}")
        if name.startswith("Tree 1"):
            say(export_text(t, feature_names=cols))
        if name.startswith("Tree 3"):
            imp = pd.Series(t.feature_importances_, index=cols).sort_values(ascending=False).head(6).round(3)
            say("Tree 3 top feature importances: " + ", ".join(f"{k} {v}" for k, v in imp.items()))
    say("Depth curve (training vs testing accuracy):")
    rows = []
    for d in range(1, 16):
        m = DecisionTreeClassifier(max_depth=d, random_state=RANDOM_STATE).fit(Xtr, ytr)
        rows.append({"depth": d, "train": round(accuracy_score(ytr, m.predict(Xtr)), 4), "test": round(accuracy_score(yte, m.predict(Xte)), 4)})
    c = pd.DataFrame(rows)
    c["gap"] = (c["train"] - c["test"]).round(4)
    show(c, index=False)


def make_ada(**kw):
    stump = DecisionTreeClassifier(max_depth=1, random_state=RANDOM_STATE)
    try:
        return AdaBoostClassifier(estimator=stump, algorithm="SAMME", random_state=RANDOM_STATE, **kw)
    except TypeError:
        return AdaBoostClassifier(estimator=stump, random_state=RANDOM_STATE, **kw)


@safe
def ada_readings():
    section("AdaBoost: re-fit with the chosen settings to read the three charts")
    meta = load_json("ada_metrics.json") or {}
    lr, n = meta.get("best_learning_rate", 1.0), meta.get("best_n_estimators", 274)
    say(f"settings used: learning_rate={lr}, n_estimators={n}")
    tr, te, cols = load_split()
    Xtr, ytr = tr[cols], tr[LABEL_COL]
    X_in, X_val, y_in, y_val = train_test_split(Xtr, ytr, test_size=0.20, stratify=ytr, random_state=RANDOM_STATE)
    m_in = make_ada(n_estimators=n, learning_rate=lr).fit(X_in, y_in)
    tr_acc = [accuracy_score(y_in, p) for p in m_in.staged_predict(X_in)]
    va_acc = [accuracy_score(y_val, p) for p in m_in.staged_predict(X_val)]
    marks = sorted({1, 10, 25, 50, 100, 150, 200, 250, len(va_acc)} & set(range(1, len(va_acc) + 1)))
    say("Inner-training vs validation accuracy by round:")
    show(pd.DataFrame({"round": marks, "train": [round(tr_acc[i - 1], 4) for i in marks], "validation": [round(va_acc[i - 1], 4) for i in marks]}), index=False)
    say(f"validation accuracy: max {max(va_acc):.4f} at round {int(np.argmax(va_acc)) + 1}; final-round value {va_acc[-1]:.4f}")

    final = make_ada(n_estimators=n, learning_rate=lr).fit(Xtr, ytr)           # same as the final model in adaboost.py
    k = len(final.estimators_)
    a, e = final.estimator_weights_[:k], final.estimator_errors_[:k]
    say(f"alpha: first 10 rounds mean {a[:10].mean():.3f}; rounds 11-100 mean {a[10:100].mean():.3f}; last 50 rounds mean {a[-50:].mean():.3f}; "
        f"min {a.min():.3f}, max {a.max():.3f}")
    say(f"weighted error: first 10 mean {e[:10].mean():.3f}; rounds 11-100 mean {e[10:100].mean():.3f}; last 50 mean {e[-50:].mean():.3f}; "
        f"min {e.min():.3f}, max {e.max():.3f}")
    say(f"correlation of alpha with round number: {stats.spearmanr(np.arange(k), a)[0]:.2f}; of weighted error with round number: {stats.spearmanr(np.arange(k), e)[0]:.2f}")
    imp = pd.Series(final.feature_importances_, index=cols).sort_values(ascending=False).head(8).round(3)
    say("AdaBoost top feature importances: " + ", ".join(f"{k_} {v}" for k_, v in imp.items()))


def main():
    clean = load_clean()
    say(f"Loaded {len(clean):,} cleaned films.")
    eda_readings(clean)
    cluster_readings()
    pca_readings()
    nb_readings()
    dt_readings()
    ada_readings()
    with open(f"{DATA_DIR}/final_summary.txt", "w") as f:
        f.write("\n".join(LOG))
    print("\nDone. Everything above is saved in output/data/final_summary.txt")


if __name__ == "__main__":
    main()
