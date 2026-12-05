"""
XGBoost -- Module 5
====================
Predicts a film's rating tier (Low / Medium / High) with the xgboost package, using a validation set for EARLY
STOPPING, and ends with one table comparing EVERY supervised model on the site on the same test films.

  training set (80% of films)  ->  inner-train (80%)  +  validation (20%)     <- early stopping / tuning here
  testing set  (20% of films)                                                  <- scored once, at the end

Settings tuned (two grids):  learning_rate x max_depth   and   reg_lambda x gamma (the regularization penalties).

Run order:  imdb_pipeline.py -> naive_bayes.py -> decision_trees.py -> regression.py -> adaboost.py
            -> gradient_boosting.py -> xgboost_model.py
(The comparison table reads the metrics files those scripts saved; any that are missing are skipped.)

HOW TO RUN:
    pip install pandas numpy scikit-learn matplotlib seaborn xgboost
    python xgboost_model.py

NOTE: this file is named xgboost_model.py on purpose. A file called xgboost.py would shadow the real package.

OUTPUT: output/charts/xgb-overview-objective.png, xgb-overview-regularization.png, xgb-overview-early-stopping.png,
                       xgb-tuning-heatmaps.png, xgb-validation-curves.png, xgb-confusion-matrix.png,
                       xgb-feature-importance.png, xgb-all-models-comparison.png
        output/samples/xgb-label-encoding.png
        output/data/xgb_metrics.json, all_models_comparison.csv
"""

import os
import json
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
from xgboost import XGBClassifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

warnings.filterwarnings("ignore")

DATA_DIR = "output/data"
SAMPLES_DIR = "output/samples"
CHARTS_DIR = "output/charts"
for d in [DATA_DIR, SAMPLES_DIR, CHARTS_DIR]:
    os.makedirs(d, exist_ok=True)

LABEL_COL = "rating_class"
CLASS_ORDER = ["Low", "Medium", "High"]
CLASS_CODE = {c: i for i, c in enumerate(CLASS_ORDER)}      # XGBoost needs integer class labels
RANDOM_STATE = 42
N_MAX = 1000               # upper limit on boosting rounds; early stopping normally ends training far sooner
EARLY_STOP = 30            # stop when validation loss has not improved for this many rounds
LEARNING_RATES = [0.05, 0.1, 0.3]
MAX_DEPTHS = [3, 5, 7]
REG_LAMBDAS = [0, 1, 10, 50]
GAMMAS = [0, 0.5, 2]

sns.set_theme(style="whitegrid", font_scale=0.95)
GOLD, SLATE, RED = "#C9A05C", "#9CA3AF", "#A8442E"

_major, _minor = (int(v) for v in xgb.__version__.split(".")[:2])
if (_major, _minor) < (1, 6):
    raise SystemExit(f"xgboost {xgb.__version__} is too old for this script. Run:  pip install -U xgboost")


def make_xgb(learning_rate=0.1, max_depth=5, reg_lambda=1.0, gamma=0.0, n_estimators=N_MAX, early_stopping=True):
    """Gradient-boosted trees with XGBoost's regularized objective. eval_metric lists merror (accuracy) first and
    mlogloss LAST, because XGBoost early-stops on the last metric listed."""
    return XGBClassifier(objective="multi:softprob", n_estimators=n_estimators, learning_rate=learning_rate,
                         max_depth=max_depth, reg_lambda=reg_lambda, gamma=gamma, tree_method="hist",
                         eval_metric=["merror", "mlogloss"],
                         early_stopping_rounds=EARLY_STOP if early_stopping else None,
                         importance_type="gain", random_state=RANDOM_STATE, n_jobs=-1, verbosity=0)


def fit_with_validation(model, X_tr, y_tr_i, X_val, y_val_i):
    model.fit(X_tr, y_tr_i, eval_set=[(X_tr, y_tr_i), (X_val, y_val_i)], verbose=False)
    ev = model.evals_result()
    best = int(model.best_iteration)
    val_acc = 1 - np.array(ev["validation_1"]["merror"])
    val_loss = np.array(ev["validation_1"]["mlogloss"])
    tr_loss = np.array(ev["validation_0"]["mlogloss"])
    leaves = int((model.get_booster().trees_to_dataframe()["Feature"] == "Leaf").sum())
    return {"best_round": best + 1, "val_acc": float(val_acc[best]), "val_loss": float(val_loss[best]),
            "curve_acc": val_acc, "curve_val_loss": val_loss, "curve_tr_loss": tr_loss, "leaves": leaves}


def plot_confusion(cm, title, path):
    pct = cm / cm.sum(axis=1, keepdims=True) * 100
    annot = np.array([[f"{cm[i, j]:,}\n({pct[i, j]:.0f}%)" for j in range(3)] for i in range(3)])
    plt.figure(figsize=(6, 4.8))
    sns.heatmap(cm, annot=annot, fmt="", cmap="flare", cbar=False, xticklabels=CLASS_ORDER, yticklabels=CLASS_ORDER)
    plt.title(title)
    plt.xlabel("Predicted class")
    plt.ylabel("Actual class")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


# ============================================================
# STEP 1 -- LOAD + SHOW THE ENCODING STEPS (everything must be numeric)
# ============================================================
def load_data():
    print("=== STEP 1: Loading the Part 3 train/test split ===")
    try:
        train = pd.read_csv(os.path.join(DATA_DIR, "train_set.csv"))
        test = pd.read_csv(os.path.join(DATA_DIR, "test_set.csv"))
    except FileNotFoundError as e:
        raise SystemExit(f"Missing file: {e.filename}\nRun imdb_pipeline.py and naive_bayes.py first.")
    feature_cols = [c for c in train.columns if c not in ("tconst", LABEL_COL)]
    bad = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(train[c])]
    if bad:
        raise SystemExit(f"Non-numeric input column(s) {bad}. Re-run naive_bayes.py (it rebuilds the split).")
    assert len(set(train["tconst"]) & set(test["tconst"])) == 0
    print(f"  Train: {len(train):,} | Test: {len(test):,} | Overlap: 0 | Inputs: {len(feature_cols)} numeric features")
    return train, test, feature_cols


def label_encoding_image(train):
    """The class label is text (Low/Medium/High); XGBoost needs the integers 0, 1, 2."""
    demo = train[["tconst", LABEL_COL]].sample(6, random_state=4).copy()
    demo["label code"] = demo[LABEL_COL].map(CLASS_CODE)
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.axis("off")
    ax.set_title("Encoding the target: text label -> integer code (Low = 0, Medium = 1, High = 2)",
                 fontsize=10, fontweight="bold", loc="left")
    tbl = ax.table(cellText=demo.astype(str).values, colLabels=["tconst", "rating_class (text)", "label code (number)"],
                   cellLoc="center", loc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.5)
    plt.tight_layout()
    plt.savefig(f"{SAMPLES_DIR}/xgb-label-encoding.png", dpi=170, bbox_inches="tight")
    plt.close()


# ============================================================
# STEP 2 -- OVERVIEW ILLUSTRATIONS (toy numbers, not the movie data)
# ============================================================
def overview_images():
    print("\n=== STEP 2: Overview illustrations ===")

    # (1) the regularized objective, as a labelled diagram
    fig, ax = plt.subplots(figsize=(12, 4.4))
    ax.set_xlim(0, 12); ax.set_ylim(0, 4.4); ax.axis("off")
    def box(x, y, w, h, text, color):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=color, ec="#555", lw=1.3))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10)
    ax.text(0.1, 3.9, "XGBoost minimizes:", fontsize=12, fontweight="bold")
    box(0.1, 2.1, 4.2, 1.4, "Training loss\n(how badly the predictions miss)", "#ead9b6")
    ax.text(4.6, 2.8, "+", fontsize=26, ha="center", va="center")
    box(4.9, 2.1, 7.0, 1.4, "Penalty for complexity,  summed over every tree", "#e6c9c0")
    box(4.9, 0.25, 3.3, 1.5, r"$\gamma \cdot T$" + "\nT = number of leaves\n(each extra leaf must earn its keep)", "#f3ead7")
    box(8.6, 0.25, 3.3, 1.5, r"$\frac{1}{2}\lambda \sum w^2$" + "\nw = leaf weights (scores)\n(big leaf scores are shrunk)", "#f3ead7")
    ax.annotate("", xy=(6.5, 1.75), xytext=(7.5, 2.1), arrowprops=dict(arrowstyle="->", color="#555"))
    ax.annotate("", xy=(10.2, 1.75), xytext=(9.3, 2.1), arrowprops=dict(arrowstyle="->", color="#555"))
    ax.text(0.1, 1.0, "Plus: a learning rate that shrinks every new tree,\nand EARLY STOPPING when validation loss stops improving.",
            fontsize=10, va="center", style="italic")
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/xgb-overview-objective.png", dpi=160)
    plt.close()

    # (2) what the penalties do: prune weak splits (gamma) and shrink small leaves (lambda)
    lam = 1.0
    cands = {"A": (-8, 6, 9, 7), "B": (-5, 8, 6, 9), "C": (-3, 10, 3, 9), "D": (-2, 7, 2.2, 10), "E": (-0.8, 9, 0.9, 8)}
    def gain(gl, hl, gr, hr):
        return 0.5 * (gl**2 / (hl + lam) + gr**2 / (hr + lam) - (gl + gr)**2 / (hl + hr + lam))
    names, gains = list(cands), [gain(*v) for v in cands.values()]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    bars = ax.bar(names, gains, color=GOLD)
    gamma = 2.0
    ax.axhline(gamma, color=RED, ls="--", lw=2, label=f"penalty gamma = {gamma}: a split is kept only if gain > gamma")
    for b, g in zip(bars, gains):
        ax.text(b.get_x() + b.get_width() / 2, g + 0.1, f"{g:.1f}", ha="center")
        if g <= gamma:
            b.set_color(SLATE)
    ax.set_ylim(0, max(gains) * 1.15)
    ax.set_xlabel("Candidate split"); ax.set_ylabel("Gain in the objective")
    ax.set_title("gamma prunes splits that do not improve the fit enough (grey = pruned)")
    ax.legend(fontsize=8, loc="upper right")
    ax = axes[1]
    lams = np.linspace(0, 20, 100)
    for (G, H, label, color) in [(-12, 10, "leaf with lots of data (H = 10)", GOLD), (-1.2, 1, "leaf with little data (H = 1)", RED)]:
        ax.plot(lams, -G / (H + lams), color=color, lw=3, label=label)
    ax.set_xlabel("Penalty lambda"); ax.set_ylabel("Leaf weight (score the leaf adds)")
    ax.set_title("lambda shrinks leaf scores, and shrinks thinly supported leaves the most")
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/xgb-overview-regularization.png", dpi=160)
    plt.close()
    print("  toy split gains:", {n: round(g, 2) for n, g in zip(names, gains)})

    # (3) early stopping on toy data
    X, y = make_classification(n_samples=3000, n_features=10, n_informative=4, flip_y=0.2, class_sep=0.8, random_state=3)
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.4, random_state=3)
    m = XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=5, eval_metric="logloss", random_state=0, verbosity=0)
    m.fit(Xa, ya, eval_set=[(Xa, ya), (Xb, yb)], verbose=False)
    ev = m.evals_result()
    tr, va = np.array(ev["validation_0"]["logloss"]), np.array(ev["validation_1"]["logloss"])
    best = int(np.argmin(va)) + 1
    stop = best + EARLY_STOP
    plt.figure(figsize=(8.5, 4.8))
    plt.plot(range(1, len(tr) + 1), tr, color=SLATE, lw=2, label="Training loss (keeps falling)")
    plt.plot(range(1, len(va) + 1), va, color=GOLD, lw=2, label="Validation loss")
    plt.axvline(best, color=RED, ls="--", label=f"best round = {best}")
    plt.axvline(stop, color="black", ls=":", label=f"early stopping halts at round {stop}\n({EARLY_STOP} rounds with no improvement)")
    plt.axvspan(stop, len(tr), color="red", alpha=0.07)
    plt.text(stop + 5, tr.max() * 0.93, "rounds saved:\nonly more overfitting", fontsize=9)
    plt.xlabel("Boosting round"); plt.ylabel("Loss (lower is better)")
    plt.title("Early stopping: stop when validation loss stops improving (toy data)")
    plt.legend(fontsize=8, loc="center right")
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/xgb-overview-early-stopping.png", dpi=160)
    plt.close()


# ============================================================
# STEP 3 -- TUNING
# ============================================================
def tune(X_tr, y_tr, X_val, y_val):
    print("\n=== STEP 3a: Tuning learning_rate x max_depth (with early stopping) ===")
    rows, store = [], {}
    for depth in MAX_DEPTHS:
        for lr in LEARNING_RATES:
            t0 = time.time()
            r = fit_with_validation(make_xgb(learning_rate=lr, max_depth=depth), X_tr, y_tr, X_val, y_val)
            rows.append({"learning_rate": lr, "max_depth": depth, "best_round": r["best_round"],
                         "val_accuracy": round(r["val_acc"], 4), "val_logloss": round(r["val_loss"], 4)})
            store[(lr, depth)] = r
            print(f"  lr={lr:<5} depth={depth}: validation accuracy {r['val_acc']:.4f} at round {r['best_round']} ({time.time() - t0:.0f}s)")
    g1 = pd.DataFrame(rows)
    b = g1.sort_values(["val_accuracy", "val_logloss"], ascending=[False, True]).iloc[0]
    best_lr, best_depth = float(b["learning_rate"]), int(b["max_depth"])
    print(f"  Best so far: learning_rate={best_lr}, max_depth={best_depth} (validation accuracy {b['val_accuracy']:.4f})")

    print("\n=== STEP 3b: Tuning the regularization penalties reg_lambda x gamma ===")
    rows2 = []
    for lam in REG_LAMBDAS:
        for gam in GAMMAS:
            r = fit_with_validation(make_xgb(best_lr, best_depth, reg_lambda=lam, gamma=gam), X_tr, y_tr, X_val, y_val)
            rows2.append({"reg_lambda": lam, "gamma": gam, "best_round": r["best_round"],
                          "val_accuracy": round(r["val_acc"], 4), "val_logloss": round(r["val_loss"], 4), "leaves": r["leaves"]})
            print(f"  lambda={lam:<3} gamma={gam:<4}: validation accuracy {r['val_acc']:.4f}, best round {r['best_round']}, total leaves {r['leaves']:,}")
    g2 = pd.DataFrame(rows2)
    b2 = g2.sort_values(["val_accuracy", "val_logloss"], ascending=[False, True]).iloc[0]
    best_lam, best_gam, best_round = float(b2["reg_lambda"]), float(b2["gamma"]), int(b2["best_round"])
    print(f"  BEST: learning_rate={best_lr}, max_depth={best_depth}, reg_lambda={best_lam}, gamma={best_gam}, "
          f"rounds={best_round} (validation accuracy {b2['val_accuracy']:.4f})")

    # heat maps
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    p1 = g1.pivot(index="learning_rate", columns="max_depth", values="val_accuracy")
    r1 = g1.pivot(index="learning_rate", columns="max_depth", values="best_round")
    sns.heatmap(p1, annot=p1.round(3).astype(str) + "\n(" + r1.astype(int).astype(str) + " rounds)", fmt="", cmap="flare_r",
                ax=axes[0], cbar_kws={"label": "Validation accuracy"})
    axes[0].set_title("Grid 1: learning rate x maximum depth")
    axes[0].set_xlabel("Maximum tree depth"); axes[0].set_ylabel("Learning rate")
    p2 = g2.pivot(index="reg_lambda", columns="gamma", values="val_accuracy")
    l2 = g2.pivot(index="reg_lambda", columns="gamma", values="leaves")
    sns.heatmap(p2, annot=p2.round(3).astype(str) + "\n(" + l2.astype(int).astype(str) + " leaves)", fmt="", cmap="flare_r",
                ax=axes[1], cbar_kws={"label": "Validation accuracy"})
    axes[1].set_title(f"Grid 2: penalties (learning rate {best_lr}, depth {best_depth})")
    axes[1].set_xlabel("gamma (penalty per leaf)"); axes[1].set_ylabel("reg_lambda (penalty on leaf scores)")
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/xgb-tuning-heatmaps.png", dpi=160)
    plt.close()

    # validation curves + early stopping view for the chosen setting
    chosen = fit_with_validation(make_xgb(best_lr, best_depth, best_lam, best_gam), X_tr, y_tr, X_val, y_val)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    palette = dict(zip(LEARNING_RATES, sns.color_palette("flare", len(LEARNING_RATES))))
    for lr in LEARNING_RATES:
        d = int(g1[g1.learning_rate == lr].sort_values("val_accuracy", ascending=False).iloc[0]["max_depth"])
        c = store[(lr, d)]["curve_acc"]
        axes[0].plot(np.arange(1, len(c) + 1), c, color=palette[lr], lw=2, label=f"learning rate {lr} (depth {d})")
    axes[0].set_xlabel("Boosting round"); axes[0].set_ylabel("Validation accuracy")
    axes[0].set_title("Validation accuracy as rounds are added (each run stops early)"); axes[0].legend(fontsize=8)
    axes[1].plot(np.arange(1, len(chosen["curve_tr_loss"]) + 1), chosen["curve_tr_loss"], color=SLATE, lw=2, label="Training loss")
    axes[1].plot(np.arange(1, len(chosen["curve_val_loss"]) + 1), chosen["curve_val_loss"], color=GOLD, lw=2, label="Validation loss")
    axes[1].axvline(chosen["best_round"], color=RED, ls="--", label=f"best round = {chosen['best_round']}")
    axes[1].set_xlabel("Boosting round"); axes[1].set_ylabel("Log loss (lower is better)")
    axes[1].set_title(f"Early stopping, chosen settings (training stopped at round {len(chosen['curve_val_loss'])})")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/xgb-validation-curves.png", dpi=160)
    plt.close()
    return best_lr, best_depth, best_lam, best_gam, best_round, g1, g2, float(b2["val_accuracy"]), len(chosen["curve_val_loss"])


# ============================================================
# STEP 5 -- ONE TABLE COMPARING EVERY SUPERVISED MODEL ON THE SAME TEST SET
# ============================================================
def load_json(name):
    path = f"{DATA_DIR}/{name}"
    return json.load(open(path)) if os.path.exists(path) else None


def comparison_table(xgb_acc, xgb_cm, baseline):
    print("\n=== STEP 5: Every supervised model on the same test set ===")
    rows = []
    def add(name, acc, cm):
        cm = np.array(cm)
        rec = cm.diagonal() / cm.sum(axis=1)
        rev = (cm[0, 2] + cm[2, 0]) / (cm[0].sum() + cm[2].sum())
        rows.append({"model": name, "test_accuracy": round(float(acc), 4), "recall_low": round(float(rec[0]), 3),
                     "recall_medium": round(float(rec[1]), 3), "recall_high": round(float(rec[2]), 3),
                     "low_high_reversals": round(float(rev), 3)})
    nb = load_json("nb_metrics.json")
    if nb:
        best = max(["multinomial", "bernoulli", "gaussian"], key=lambda k: nb[k]["accuracy"])
        add(f"Naive Bayes ({best}, best of 3 variants)", nb[best]["accuracy"], nb[best]["confusion_matrix"])
    ada = load_json("ada_metrics.json")
    if ada:
        add(f"Decision tree (depth {ada['decision_tree_tuned_on_validation']['best_depth']}, tuned on validation)",
            ada["decision_tree_tuned_on_validation"]["test_accuracy"], ada["decision_tree_tuned_on_validation"]["confusion_matrix"])
    reg = load_json("regression_metrics.json")
    if reg and "logistic_3class" in reg:
        add("Logistic regression (3 tiers)", reg["logistic_3class"]["accuracy"], reg["logistic_3class"]["confusion_matrix"])
    if ada:
        add("AdaBoost", ada["adaboost"]["test_accuracy"], ada["adaboost"]["confusion_matrix"])
    gb = load_json("gb_metrics.json")
    if gb:
        add("Gradient boosting", gb["gradient_boosting"]["test_accuracy"], gb["gradient_boosting"]["confusion_matrix"])
    add("XGBoost", xgb_acc, xgb_cm)
    for label, ok in [("nb_metrics.json", nb), ("ada_metrics.json", ada), ("regression_metrics.json", reg), ("gb_metrics.json", gb)]:
        if not ok:
            print(f"  (skipped: {label} not found -- run the script that creates it to include that model)")
    table = pd.DataFrame(rows).sort_values("test_accuracy", ascending=False).reset_index(drop=True)
    table.to_csv(f"{DATA_DIR}/all_models_comparison.csv", index=False)
    print(f"  Baseline (always guess the most common tier): {baseline:.4f}")
    print(table.to_string(index=False))
    if len(table) > 1:
        print(f"\n  Best: {table.loc[0, 'model']} at {table.loc[0, 'test_accuracy']:.4f}; second: {table.loc[1, 'model']} "
              f"at {table.loc[1, 'test_accuracy']:.4f}; gap = {100 * (table.loc[0, 'test_accuracy'] - table.loc[1, 'test_accuracy']):.2f} points; "
              f"best vs baseline = +{100 * (table.loc[0, 'test_accuracy'] - baseline):.1f} points; "
              f"spread between best and worst = {100 * (table['test_accuracy'].max() - table['test_accuracy'].min()):.1f} points")

    plot = table.iloc[::-1]
    plt.figure(figsize=(9.5, 4.8))
    colors = [RED if m == "XGBoost" else GOLD for m in plot["model"]]
    bars = plt.barh(plot["model"], plot["test_accuracy"], color=colors)
    for b, v in zip(bars, plot["test_accuracy"]):
        plt.text(v + 0.002, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center")
    plt.axvline(baseline, color=SLATE, ls="--", label=f"always guess the most common tier ({baseline:.3f})")
    plt.xlim(0.3, plot["test_accuracy"].max() + 0.05)
    plt.xlabel("Test-set accuracy (3 rating tiers, same 24,575 films)")
    plt.title("Every Supervised Model on the Same Test Films")
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/xgb-all-models-comparison.png", dpi=160)
    plt.close()
    return table


# ============================================================
# MAIN
# ============================================================
def main():
    train, test, feature_cols = load_data()
    label_encoding_image(train)
    overview_images()

    y_train_i = train[LABEL_COL].map(CLASS_CODE)
    y_test_i = test[LABEL_COL].map(CLASS_CODE)
    X_train, X_test = train[feature_cols], test[feature_cols]
    baseline = float(test[LABEL_COL].value_counts(normalize=True).max())
    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train_i, test_size=0.20, stratify=y_train_i, random_state=RANDOM_STATE)
    assert len(set(X_tr.index) & set(X_val.index)) == 0
    print(f"\n  Inner-train: {len(X_tr):,} | Validation: {len(X_val):,} | Test (untouched): {len(X_test):,}")
    print(f"  Baseline (always guess the most common class): {baseline:.4f}")

    best_lr, best_depth, best_lam, best_gam, best_round, g1, g2, val_acc, stopped_at = tune(X_tr, y_tr, X_val, y_val)

    print("\n=== STEP 4: Final model, scored once on the testing set ===")
    final = make_xgb(best_lr, best_depth, best_lam, best_gam, n_estimators=best_round, early_stopping=False)
    final.fit(X_train, y_train_i, verbose=False)            # refit on ALL training films with the chosen number of rounds
    pred = final.predict(X_test)
    acc = accuracy_score(y_test_i, pred)
    cm = confusion_matrix(y_test_i, pred, labels=[0, 1, 2])
    print(f"  XGBoost ({best_round} rounds, lr={best_lr}, depth={best_depth}, lambda={best_lam}, gamma={best_gam}): test accuracy = {acc:.4f}")
    print(cm)
    print(classification_report(y_test_i, pred, target_names=CLASS_ORDER, digits=3))
    plot_confusion(cm, f"XGBoost  (accuracy = {acc:.3f})", f"{CHARTS_DIR}/xgb-confusion-matrix.png")

    imp = pd.Series(final.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print("  Top features by importance (gain):\n" + imp.head(10).round(4).to_string())
    imp.head(10).iloc[::-1].plot(kind="barh", color=GOLD, figsize=(7.5, 5))
    plt.title("XGBoost: Top 10 Feature Importances (gain)")
    plt.xlabel("Importance (share of total improvement in the objective)")
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/xgb-feature-importance.png", dpi=160)
    plt.close()

    table = comparison_table(acc, cm, baseline)

    results = {"baseline_majority_class_accuracy": round(baseline, 4),
               "split_sizes": {"inner_train": len(X_tr), "validation": len(X_val), "test": len(X_test)},
               "best": {"learning_rate": best_lr, "max_depth": best_depth, "reg_lambda": best_lam, "gamma": best_gam,
                        "rounds": best_round, "validation_accuracy": round(val_acc, 4), "early_stopped_at_round": stopped_at},
               "grid1": g1.to_dict(orient="records"), "grid2": g2.to_dict(orient="records"),
               "xgboost": {"test_accuracy": round(float(acc), 4), "confusion_matrix": cm.tolist(),
                           "report": classification_report(y_test_i, pred, target_names=CLASS_ORDER, output_dict=True)},
               "top_features": imp.head(10).round(4).to_dict(),
               "all_models": table.to_dict(orient="records")}
    with open(f"{DATA_DIR}/xgb_metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nDone. Charts -> output/charts/, comparison -> output/data/all_models_comparison.csv")


if __name__ == "__main__":
    main()
