"""
Q&A figures and Conclusions charts
===================================
 1. Computes the figures behind the answers to the ten Q&A questions (genre, year, runtime, director experience, votes,
    franchise status, which facts matter most, international reach, genre count, and era). Every question runs on its own,
    so a problem with one cannot stop the others.
 2. Redraws the five plain-language charts used on the Conclusions tab.

Run after imdb_pipeline.py, and after naive_bayes.py, decision_trees.py, regression.py, adaboost.py, gradient_boosting.py
and xgboost_model.py, which save the metrics files used by the charts and by Q7.

HOW TO RUN:
    pip install pandas numpy scipy matplotlib seaborn
    python qa_and_conclusion_charts.py          (about 15 seconds)

OUTPUT: everything printed is also saved to output/data/qa_summary.txt
        output/charts/conc-genre.png, conc-votes.png, conc-explained.png, conc-accuracy.png, conc-mistakes.png
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")

DATA_DIR = "output/data"
CHARTS_DIR = "output/charts"
os.makedirs(CHARTS_DIR, exist_ok=True)
CLASS_ORDER = ["Low", "Medium", "High"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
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
        except Exception as e:
            say(f"\n!! '{fn.__name__}' FAILED: {type(e).__name__}: {e}")
    wrapper.__name__ = fn.__name__
    return wrapper


def load_json(name):
    p = f"{DATA_DIR}/{name}"
    return json.load(open(p)) if os.path.exists(p) else None


def load_clean():
    clean = pd.read_csv(f"{DATA_DIR}/clean_movies.csv")
    akas = pd.read_csv(f"{DATA_DIR}/akas_region_counts.csv")
    clean = clean.merge(akas, on="tconst", how="left")
    clean["region_count"] = clean["region_count"].fillna(0)
    clean["is_franchise_heuristic"] = clean["is_franchise_heuristic"].astype(str).str.lower().eq("true")
    return clean


# ============================================================
# THE TEN QUESTIONS (each isolated)
# ============================================================
@safe
def q1(clean):
    section("Q1  Genre vs rating")
    g = clean.assign(genre=clean["genres"].str.split(",")).explode("genre")
    top = g["genre"].value_counts().head(12).index
    gm = g[g["genre"].isin(top)].groupby("genre")["averageRating"].agg(["count", "mean", "median"]).sort_values("mean", ascending=False)
    say(f"All films: n={len(clean):,}, mean rating={clean['averageRating'].mean():.3f}")
    show(gm.round(3))


@safe
def q2(clean):
    section("Q2  Rating by year / decade")
    show(clean.groupby("decade")["averageRating"].agg(["count", "mean", "median"]).round(3))
    say(f"Spearman correlation, year vs rating: {stats.spearmanr(clean['startYear'], clean['averageRating'])[0]:.3f}")


@safe
def q3(clean):
    section("Q3  Runtime vs rating")
    bins = [0, 80, 90, 100, 110, 120, 140, 400]
    lab = ["<80", "80-89", "90-99", "100-109", "110-119", "120-139", "140+"]
    show(clean.groupby(pd.cut(clean["runtimeMinutes"], bins=bins, labels=lab, right=False), observed=True)["averageRating"].agg(["count", "mean"]).round(3))


@safe
def q4(clean):
    section("Q4  Director experience vs rating")
    p = f"{DATA_DIR}/director_info.csv"
    if not os.path.exists(p):
        say("director_info.csv not found.")
        return
    d = pd.read_csv(p).merge(clean[["tconst", "averageRating"]], on="tconst").dropna(subset=["director"])
    dd = d.groupby("director").agg(films=("tconst", "count"), mean_rating=("averageRating", "mean"))
    dd = dd[dd["films"] >= 3]
    say(f"Directors with at least 3 films in the dataset: {len(dd):,}; most films by one director: {dd['films'].max()}")
    say(f"Spearman correlation, films vs mean rating: {stats.spearmanr(dd['films'], dd['mean_rating'])[0]:.3f}")
    band = pd.cut(dd["films"], [2, 4, 9, 1000], labels=["3-4 films", "5-9 films", "10+ films"])
    show(dd.groupby(band, observed=True)["mean_rating"].agg(["count", "mean"]).round(3))


@safe
def q5(clean):
    section("Q5  Votes vs how extreme the rating is")
    q = pd.qcut(clean["numVotes"], 5, labels=["1 fewest", "2", "3", "4", "5 most"])
    t = clean.groupby(q, observed=True).agg(votes_min=("numVotes", "min"), votes_max=("numVotes", "max"), n=("averageRating", "size"),
                                            mean=("averageRating", "mean"), sd=("averageRating", "std"))
    t["share_le_4.5"] = clean.groupby(q, observed=True)["averageRating"].apply(lambda s: (s <= 4.5).mean())
    t["share_ge_8.0"] = clean.groupby(q, observed=True)["averageRating"].apply(lambda s: (s >= 8.0).mean())
    show(t.round(3))
    say(f"Spearman correlation, votes vs rating: {stats.spearmanr(clean['numVotes'], clean['averageRating'])[0]:.3f}")


@safe
def q6(clean):
    section("Q6  Sequels / franchise (title-pattern heuristic) vs standalone")
    show(clean.groupby("is_franchise_heuristic").agg(n=("averageRating", "size"), mean=("averageRating", "mean"), median=("averageRating", "median"),
                                                     sd=("averageRating", "std"), mean_votes=("numVotes", "mean")).round(3))
    q = pd.qcut(clean["numVotes"], 5, labels=["1 fewest", "2", "3", "4", "5 most"])
    say("Mean rating within each vote-count group (a fairer comparison):")
    show(clean.groupby([q, "is_franchise_heuristic"], observed=True)["averageRating"].mean().unstack().round(3))


@safe
def q7():
    section("Q7  Which facts matter most (from the saved model results)")
    x = load_json("xgb_metrics.json")
    if x and "top_features" in x:
        tf = pd.Series(x["top_features"])
        say("XGBoost top features by importance (gain):")
        show(tf.round(4).to_frame("importance"))
        say(f"documentary + horror share of total importance: {tf.get('genre_Documentary', 0) + tf.get('genre_Horror', 0):.3f}")
    else:
        say("xgb_metrics.json not found - run xgboost_model.py first.")


@safe
def q8(clean):
    section("Q8  International release breadth")
    r = pd.qcut(clean["region_count"], 5, duplicates="drop")
    show(clean.groupby(r, observed=True)["averageRating"].agg(["count", "mean"]).round(3))
    say(f"Spearman correlation, regions vs rating: {stats.spearmanr(clean['region_count'], clean['averageRating'])[0]:.3f}")


@safe
def q9(clean):
    section("Q9  Number of genre tags")
    show(clean.groupby(clean["num_genres"].clip(upper=3))["averageRating"].agg(["count", "mean"]).round(3))


@safe
def q10(clean):
    section("Q10 Theatrical era vs streaming era (split at 2015)")
    show(clean.groupby("era")["averageRating"].agg(["count", "mean", "median", "std"]).round(3))
    show(clean.groupby("era")["numVotes"].median().to_frame("median_votes"))
    show(clean[clean["startYear"] >= 2005].groupby("startYear")["averageRating"].agg(["count", "mean"]).round(3))


# ============================================================
# CONCLUSIONS CHARTS (plain language, no model names)
# ============================================================
def collect_models():
    out = {}
    nb = load_json("nb_metrics.json")
    if nb:
        k = max(["multinomial", "bernoulli", "gaussian"], key=lambda x: nb[x]["accuracy"])
        out["nb"] = (nb[k]["accuracy"], nb[k]["confusion_matrix"])
    ada = load_json("ada_metrics.json")
    if ada:
        out["tree"] = (ada["decision_tree_tuned_on_validation"]["test_accuracy"], ada["decision_tree_tuned_on_validation"]["confusion_matrix"])
        out["adaboost"] = (ada["adaboost"]["test_accuracy"], ada["adaboost"]["confusion_matrix"])
    reg = load_json("regression_metrics.json")
    if reg and "logistic_3class" in reg:
        out["logistic"] = (reg["logistic_3class"]["accuracy"], reg["logistic_3class"]["confusion_matrix"])
    for f, key in [("gb_metrics.json", "gradient_boosting"), ("xgb_metrics.json", "xgboost")]:
        m = load_json(f)
        if m:
            out[key] = (m[key]["test_accuracy"], m[key]["confusion_matrix"])
    return out


@safe
def conclusion_charts(clean):
    section("Conclusions charts")
    g = clean.assign(genre=clean["genres"].str.split(",")).explode("genre")
    top = g["genre"].value_counts().head(12).index
    gm = g[g["genre"].isin(top)].groupby("genre")["averageRating"].mean().sort_values()
    mean_all = clean["averageRating"].mean()
    plt.figure(figsize=(8, 5.4))
    plt.barh(gm.index, gm.values, color=[GOLD if v >= mean_all else SLATE for v in gm.values])
    plt.axvline(mean_all, color=RED, ls="--", label=f"all films: {mean_all:.2f}")
    for i, v in enumerate(gm.values):
        plt.text(v + 0.02, i, f"{v:.2f}", va="center", fontsize=9)
    plt.xlim(gm.min() - 0.3, gm.max() + 0.3)
    plt.xlabel("Average audience rating (out of 10)")
    plt.title("Some kinds of film are rated higher than others")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/conc-genre.png", dpi=160)
    plt.close()

    q = pd.qcut(clean["numVotes"], 5, labels=["Fewest\nvotes", "Few", "Middle", "Many", "Most\nvotes"])
    vm = clean.groupby(q, observed=True)["averageRating"].mean()
    plt.figure(figsize=(7.2, 4.8))
    bars = plt.bar(vm.index.astype(str), vm.values, color=GOLD)
    for b, v in zip(bars, vm.values):
        plt.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center")
    plt.ylim(vm.min() - 0.4, vm.max() + 0.35)
    plt.ylabel("Average audience rating (out of 10)")
    plt.title("Films that more people rate tend to be rated higher")
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/conc-votes.png", dpi=160)
    plt.close()

    reg = load_json("regression_metrics.json")
    if reg:
        r2 = reg["linear"]["test_r2"]
        fig, ax = plt.subplots(figsize=(9.5, 3.0))
        ax.barh([0], [r2 * 100], color=GOLD, height=0.5)
        ax.barh([0], [(1 - r2) * 100], left=[r2 * 100], color=SLATE, height=0.5)
        ax.text(r2 * 50, 0, f"Traced to facts about\nthe film: {r2 * 100:.0f}%", ha="center", va="center", fontsize=11)
        ax.text(r2 * 100 + (1 - r2) * 50, 0, f"Everything else (story, acting, direction,\ntaste, timing): {(1 - r2) * 100:.0f}%", ha="center", va="center", fontsize=11)
        ax.set_xlim(0, 100)
        ax.axis("off")
        ax.set_title("Why two films get different ratings", loc="left")
        fig.text(0.01, 0.02, "Based on a simple analysis of the facts; more flexible approaches sorted films somewhat better, so one third is a floor, not a ceiling.",
                 fontsize=8, color="gray")
        plt.tight_layout(rect=(0, 0.06, 1, 1))
        plt.savefig(f"{CHARTS_DIR}/conc-explained.png", dpi=160)
        plt.close()

    models = collect_models()
    if models:
        base = (load_json("nb_metrics.json") or {}).get("baseline_majority_class_accuracy", 1 / 3)
        simple = max((v[0] for k, v in models.items() if k not in ("gradient_boosting", "xgboost")), default=None)
        flexible = max((v[0] for k, v in models.items() if k in ("gradient_boosting", "xgboost")), default=None)
        labels, vals, cols = ["Pure guessing"], [base * 100], [SLATE]
        if simple is not None:
            labels.append("Best of the simpler\napproaches"); vals.append(simple * 100); cols.append(GOLD)
        if flexible is not None:
            labels.append("Best of the most\nflexible approaches"); vals.append(flexible * 100); cols.append(RED)
        plt.figure(figsize=(7.4, 4.9))
        bars = plt.bar(labels, vals, color=cols)
        for b, v in zip(bars, vals):
            plt.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.0f}%", ha="center", fontsize=12)
        plt.ylim(0, 100)
        plt.ylabel("Films placed in the right rating level (%)")
        plt.title("Placing a film in the Low, Medium or High group")
        plt.tight_layout()
        plt.savefig(f"{CHARTS_DIR}/conc-accuracy.png", dpi=160)
        plt.close()
        say(f"Accuracy chart: guessing {base:.4f}, best simpler approach {simple}, best flexible approach {flexible}")

        best_key = max(models, key=lambda k: models[k][0])
        cm = np.array(models[best_key][1])
        rows = cm.sum(axis=1)
        right = cm.diagonal() / rows
        one = np.array([cm[0, 1] / rows[0], (cm[1, 0] + cm[1, 2]) / rows[1], cm[2, 1] / rows[2]])
        two = np.array([cm[0, 2] / rows[0], 0, cm[2, 0] / rows[2]])
        fig, ax = plt.subplots(figsize=(8, 4.2))
        y = np.arange(3)
        ax.barh(y, right * 100, color=GOLD, label="Placed correctly")
        ax.barh(y, one * 100, left=right * 100, color=SLATE, label="One level off")
        ax.barh(y, two * 100, left=(right + one) * 100, color=RED, label="Two levels off (Low <-> High)")
        ax.set_yticks(y)
        ax.set_yticklabels(["Films rated Low", "Films rated Medium", "Films rated High"])
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("Share of films (%)")
        ax.set_title("When a film is misplaced, it is usually only one level off")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.5), ncol=3, fontsize=9)
        plt.tight_layout()
        plt.savefig(f"{CHARTS_DIR}/conc-mistakes.png", dpi=160, bbox_inches="tight")
        plt.close()
        say(f"Placement chart uses: {best_key} ({models[best_key][0]:.4f}). " + "; ".join(
            f"{n_}: right {a * 100:.0f}%, one off {b * 100:.0f}%, two off {c * 100:.0f}%" for n_, a, b, c in zip(CLASS_ORDER, right, one, two)))
    say("Charts written to output/charts/ (conc-*.png)")


def main():
    clean = load_clean()
    say(f"Loaded {len(clean):,} cleaned films.")
    q1(clean); q2(clean); q3(clean); q4(clean); q5(clean); q6(clean); q7(); q8(clean); q9(clean); q10(clean)
    conclusion_charts(clean)
    with open(f"{DATA_DIR}/qa_summary.txt", "w") as f:
        f.write("\n".join(LOG))
    print("\nDone. Everything above is saved in output/data/qa_summary.txt")


if __name__ == "__main__":
    main()
