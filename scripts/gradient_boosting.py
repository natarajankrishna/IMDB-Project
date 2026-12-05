"""
Gradient Boosting -- Module 5
==============================
Predicts a film's rating tier (Low / Medium / High) with scikit-learn's HistGradientBoostingClassifier and
compares it with AdaBoost (Part 4). Uses the SAME training / testing films as Part 3, and the SAME
inner-training / validation split as AdaBoost, so every comparison is like for like.

  training set (80% of films)  ->  inner-train (80%)  +  validation (20%)     <- tune here
  testing set  (20% of films)                                                  <- score once, at the end

Settings tuned (two or more, as required): learning_rate  x  max_depth, with the number of trees (boosting
rounds) read off the validation curve.

Run order:  imdb_pipeline.py -> naive_bayes.py -> adaboost.py (optional, for the comparison) -> gradient_boosting.py

HOW TO RUN:
    pip install pandas numpy scikit-learn matplotlib seaborn
    python gradient_boosting.py          (a few minutes: 9 settings x up to 400 trees)

OUTPUT: output/charts/gb-overview-running-sum.png, gb-overview-residuals.png, gb-overview-overfitting.png,
                       gb-tuning-grid.png, gb-validation-curves.png, gb-confusion-matrices.png, gb-model-comparison.png
        output/data/gb_metrics.json
"""

import os
import json
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingClassifier, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

warnings.filterwarnings("ignore", message="X does not have valid feature names")

DATA_DIR = "output/data"
CHARTS_DIR = "output/charts"
for d in [DATA_DIR, CHARTS_DIR]:
    os.makedirs(d, exist_ok=True)

LABEL_COL = "rating_class"
CLASS_ORDER = ["Low", "Medium", "High"]
RANDOM_STATE = 42
N_MAX = 400                                  # most trees (boosting rounds) tried
LEARNING_RATES = [0.03, 0.1, 0.3]
MAX_DEPTHS = [2, 3, 5]

sns.set_theme(style="whitegrid", font_scale=0.95)
GOLD, SLATE, RED = "#C9A05C", "#9CA3AF", "#A8442E"


def make_gb(learning_rate, max_depth, max_iter):
    return HistGradientBoostingClassifier(learning_rate=learning_rate, max_depth=max_depth, max_iter=max_iter,
                                          early_stopping=False, random_state=RANDOM_STATE)


def staged_curves(model, X, y):
    """Validation log-loss and error after 1, 2, 3, ... trees (one pass through the fitted model)."""
    y_idx = pd.Categorical(y, categories=list(model.classes_)).codes
    loss, err = [], []
    for proba in model.staged_predict_proba(X):
        loss.append(float(-np.mean(np.log(np.clip(proba[np.arange(len(y_idx)), y_idx], 1e-12, 1)))))
        err.append(float(np.mean(proba.argmax(axis=1) != y_idx)))
    return np.array(loss), np.array(err)


def plot_confusion_ax(ax, cm, title):
    pct = cm / cm.sum(axis=1, keepdims=True) * 100
    annot = np.array([[f"{cm[i, j]:,}\n({pct[i, j]:.0f}%)" for j in range(3)] for i in range(3)])
    sns.heatmap(cm, annot=annot, fmt="", cmap="flare", cbar=False, ax=ax, xticklabels=CLASS_ORDER, yticklabels=CLASS_ORDER)
    ax.set_title(title)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")


# ============================================================
# STEP 1 -- LOAD THE PART 3 SPLIT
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


# ============================================================
# STEP 2 -- OVERVIEW ILLUSTRATIONS (toy data, not the movie data)
# ============================================================
def overview_images():
    print("\n=== STEP 2: Overview illustrations ===")
    rng = np.random.default_rng(5)
    x = np.sort(rng.uniform(0, 10, 90))
    y = np.sin(x) + 0.35 * rng.normal(size=x.size)
    grid = np.linspace(0, 10, 300)
    lr, depth = 0.3, 2

    # fit a running sum of small trees, saving snapshots
    F, Fg = np.full_like(y, y.mean()), np.full_like(grid, y.mean())
    snaps = {0: (Fg.copy(), np.sqrt(np.mean((y - F) ** 2)))}
    first = {}
    for m in range(1, 51):
        resid = y - F                                          # for squared error, the negative gradient IS the residual
        tree = DecisionTreeRegressor(max_depth=depth).fit(x.reshape(-1, 1), resid)
        if m == 1:
            first = {"F_before": Fg.copy(), "F_before_pts": F.copy(), "resid": resid.copy(),
                     "step": tree.predict(grid.reshape(-1, 1)), "tree": tree}
        F = F + lr * tree.predict(x.reshape(-1, 1))
        Fg = Fg + lr * tree.predict(grid.reshape(-1, 1))
        if m in (1, 5, 50):
            snaps[m] = (Fg.copy(), np.sqrt(np.mean((y - F) ** 2)))

    # (1) the running sum
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2), sharey=True)
    for ax, (m, (curve, rmse)) in zip(axes, snaps.items()):
        ax.scatter(x, y, color=SLATE, s=20)
        ax.plot(grid, np.sin(grid), color="black", lw=1, ls=":", label="true pattern")
        ax.plot(grid, curve, color=GOLD, lw=3, label="current model")
        ax.set_title("Start: just the average" if m == 0 else f"After {m} small tree{'s' if m > 1 else ''}")
        ax.text(0.03, 0.04, f"typical error = {rmse:.2f}", transform=ax.transAxes, fontsize=9)
        ax.set_xticks([])
    axes[0].legend(fontsize=8, loc="upper right")
    plt.suptitle("Gradient boosting builds its prediction as a running sum of small trees  (toy data)", y=1.02)
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/gb-overview-running-sum.png", dpi=150, bbox_inches="tight")
    plt.close()

    # (2) one round in detail: residuals -> small tree -> updated model
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    ax = axes[0]
    ax.scatter(x, y, color=SLATE, s=22)
    ax.plot(grid, first["F_before"], color=GOLD, lw=3, label="current model")
    for xi, yi, fi in zip(x, y, first["F_before_pts"]):
        ax.plot([xi, xi], [yi, fi], color=RED, lw=0.9, alpha=0.7)
    ax.plot([], [], color=RED, lw=1, label="residual = actual - predicted")
    ax.set_title("1. Find the current mistakes (residuals)")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.scatter(x, first["resid"], color=RED, s=22, label="residuals (the new target)")
    ax.plot(grid, first["step"], color="black", lw=3, drawstyle="steps-mid", label="small tree fitted to the residuals")
    ax.axhline(0, color=SLATE, lw=0.8)
    ax.set_title("2. Fit a small tree to those residuals")
    ax.legend(fontsize=8)
    ax = axes[2]
    ax.scatter(x, y, color=SLATE, s=22)
    ax.plot(grid, first["F_before"], color=SLATE, lw=2, ls="--", label="before")
    ax.plot(grid, first["F_before"] + lr * first["step"], color=GOLD, lw=3, label=f"after:  old + {lr} x tree")
    ax.set_title("3. Add a small step (learning rate 0.3)")
    ax.legend(fontsize=8)
    plt.suptitle("One round of gradient boosting with squared-error loss: the negative gradient equals the residual", y=1.03)
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/gb-overview-residuals.png", dpi=150, bbox_inches="tight")
    plt.close()

    # (3) too many trees overfit; the learning rate sets the pace
    rng = np.random.default_rng(11)
    Xa = rng.uniform(0, 10, (260, 1)); ya = np.sin(Xa[:, 0]) + 0.6 * rng.normal(size=260)
    Xb = rng.uniform(0, 10, (600, 1)); yb = np.sin(Xb[:, 0]) + 0.6 * rng.normal(size=600)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    gbr = GradientBoostingRegressor(n_estimators=600, max_depth=3, learning_rate=0.1, random_state=0).fit(Xa, ya)
    tr = [np.mean((ya - p) ** 2) for p in gbr.staged_predict(Xa)]
    te = [np.mean((yb - p) ** 2) for p in gbr.staged_predict(Xb)]
    best = int(np.argmin(te)) + 1
    axes[0].plot(range(1, 601), tr, color=SLATE, lw=2, label="Training error (keeps falling)")
    axes[0].plot(range(1, 601), te, color=GOLD, lw=2, label="Error on new data (turns back up)")
    axes[0].axvline(best, color=RED, ls="--", label=f"best number of trees = {best}")
    axes[0].set_xlabel("Number of trees"); axes[0].set_ylabel("Squared error")
    axes[0].set_title("Too many trees: the model starts memorizing noise"); axes[0].legend(fontsize=8)
    for rate, color in [(0.5, RED), (0.1, GOLD), (0.02, SLATE)]:
        g = GradientBoostingRegressor(n_estimators=600, max_depth=3, learning_rate=rate, random_state=0).fit(Xa, ya)
        e = [np.mean((yb - p) ** 2) for p in g.staged_predict(Xb)]
        axes[1].plot(range(1, 601), e, color=color, lw=2, label=f"learning rate {rate}")
    axes[1].set_xlabel("Number of trees"); axes[1].set_ylabel("Error on new data")
    axes[1].set_title("A smaller learning rate takes smaller steps and needs more trees"); axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/gb-overview-overfitting.png", dpi=160)
    plt.close()


# ============================================================
# STEP 3 -- TUNE learning_rate x max_depth, READING THE BEST NUMBER OF TREES OFF THE VALIDATION CURVE
# ============================================================
def tune(X_tr, y_tr, X_val, y_val):
    print("\n=== STEP 3: Tuning on the validation set ===")
    results, curves = [], {}
    for depth in MAX_DEPTHS:
        for lr in LEARNING_RATES:
            t0 = time.time()
            model = make_gb(lr, depth, N_MAX).fit(X_tr, y_tr)
            loss, err = staged_curves(model, X_val, y_val)
            n_best = int(np.argmin(err)) + 1
            results.append({"learning_rate": lr, "max_depth": depth, "best_trees": n_best,
                            "val_accuracy": round(1 - float(err[n_best - 1]), 4),
                            "val_logloss_at_best": round(float(loss[n_best - 1]), 4),
                            "min_val_logloss": round(float(loss.min()), 4)})
            curves[(lr, depth)] = (loss, err)
            print(f"  lr={lr:<5} depth={depth}: best validation accuracy {1 - err.min():.4f} at {n_best} trees "
                  f"({time.time() - t0:.0f}s)")
    res = pd.DataFrame(results)
    best = res.sort_values(["val_accuracy", "min_val_logloss"], ascending=[False, True]).iloc[0]
    best_lr, best_depth, best_n = float(best["learning_rate"]), int(best["max_depth"]), int(best["best_trees"])
    print(f"  BEST: learning_rate={best_lr}, max_depth={best_depth}, trees={best_n} "
          f"(validation accuracy {best['val_accuracy']:.4f})")

    # heat map of the grid
    grid = res.pivot(index="learning_rate", columns="max_depth", values="val_accuracy")
    trees = res.pivot(index="learning_rate", columns="max_depth", values="best_trees")
    annot = grid.round(3).astype(str) + "\n(" + trees.astype(int).astype(str) + " trees)"
    plt.figure(figsize=(6.8, 4.6))
    sns.heatmap(grid, annot=annot, fmt="", cmap="flare_r", cbar_kws={"label": "Validation accuracy"})
    plt.title("Tuning grid: best validation accuracy for each setting")
    plt.xlabel("Maximum tree depth"); plt.ylabel("Learning rate")
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/gb-tuning-grid.png", dpi=160)
    plt.close()

    # validation curves + overfitting view for the chosen setting
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    palette = dict(zip(LEARNING_RATES, sns.color_palette("flare", len(LEARNING_RATES))))
    for lr in LEARNING_RATES:
        d_best = int(res[res.learning_rate == lr].sort_values("val_accuracy", ascending=False).iloc[0]["max_depth"])
        err = curves[(lr, d_best)][1]
        axes[0].plot(np.arange(1, len(err) + 1), 1 - err, color=palette[lr], lw=2, label=f"learning rate {lr} (depth {d_best})")
    axes[0].scatter([best_n], [best["val_accuracy"]], color="black", zorder=3, label=f"chosen: {best_n} trees")
    axes[0].set_xlabel("Number of trees added")
    axes[0].set_ylabel("Validation accuracy")
    axes[0].set_title("Validation accuracy as trees are added")
    axes[0].legend(fontsize=8)

    chosen = make_gb(best_lr, best_depth, N_MAX).fit(X_tr, y_tr)
    tr_loss, _ = staged_curves(chosen, X_tr, y_tr)
    va_loss, _ = staged_curves(chosen, X_val, y_val)
    axes[1].plot(np.arange(1, len(tr_loss) + 1), tr_loss, color=SLATE, lw=2, label="Inner-training loss")
    axes[1].plot(np.arange(1, len(va_loss) + 1), va_loss, color=GOLD, lw=2, label="Validation loss")
    axes[1].axvline(best_n, color=RED, ls="--", label=f"chosen: {best_n} trees")
    axes[1].set_xlabel("Number of trees added")
    axes[1].set_ylabel("Log loss (lower is better)")
    axes[1].set_title(f"Training vs. validation loss (rate {best_lr}, depth {best_depth})")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/gb-validation-curves.png", dpi=160)
    plt.close()
    return best_lr, best_depth, best_n, res, float(best["val_accuracy"]), {
        "train_loss_end": round(float(tr_loss[-1]), 4), "val_loss_end": round(float(va_loss[-1]), 4),
        "val_loss_min": round(float(va_loss.min()), 4), "val_loss_min_at": int(np.argmin(va_loss)) + 1}


# ============================================================
# MAIN
# ============================================================
def main():
    train, test, feature_cols = load_data()
    X_train, y_train = train[feature_cols], train[LABEL_COL]
    X_test, y_test = test[feature_cols], test[LABEL_COL]
    baseline = float(y_test.value_counts(normalize=True).max())
    print(f"  Baseline (always guess the most common class): {baseline:.4f}")
    overview_images()

    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.20, stratify=y_train,
                                                random_state=RANDOM_STATE)
    assert len(set(X_tr.index) & set(X_val.index)) == 0
    print(f"\n  Inner-train: {len(X_tr):,} | Validation: {len(X_val):,} | Test (untouched): {len(X_test):,}")

    best_lr, best_depth, best_n, grid, val_acc, loss_info = tune(X_tr, y_tr, X_val, y_val)

    print("\n=== STEP 4: Final model, scored once on the testing set ===")
    final = make_gb(best_lr, best_depth, best_n).fit(X_train, y_train)
    pred = final.predict(X_test)
    acc = accuracy_score(y_test, pred)
    cm = confusion_matrix(y_test, pred, labels=CLASS_ORDER)
    print(f"  Gradient boosting ({best_n} trees, lr={best_lr}, depth={best_depth}): test accuracy = {acc:.4f}")
    print(cm)
    print(classification_report(y_test, pred, labels=CLASS_ORDER, digits=3))

    # ---- comparison with AdaBoost (Part 4) ----
    ada = json.load(open(f"{DATA_DIR}/ada_metrics.json")) if os.path.exists(f"{DATA_DIR}/ada_metrics.json") else None
    fig, axes = plt.subplots(1, 2 if ada else 1, figsize=(12 if ada else 6, 5))
    axes = np.atleast_1d(axes)
    plot_confusion_ax(axes[0], cm, f"Gradient boosting\naccuracy = {acc:.3f}")
    names, vals, colors = ["Always guess\nmost common", "Gradient\nboosting"], [baseline, acc], [SLATE, RED]
    comparison = {}
    if ada:
        cm_ada = np.array(ada["adaboost"]["confusion_matrix"])
        plot_confusion_ax(axes[1], cm_ada, f"AdaBoost (Part 4)\naccuracy = {ada['adaboost']['test_accuracy']:.3f}")
        names += ["AdaBoost", f"Decision tree\n(depth {ada['decision_tree_tuned_on_validation']['best_depth']})"]
        vals += [ada["adaboost"]["test_accuracy"], ada["decision_tree_tuned_on_validation"]["test_accuracy"]]
        colors += [GOLD, GOLD]
        comparison = {"adaboost_test_accuracy": ada["adaboost"]["test_accuracy"],
                      "gradient_boosting_minus_adaboost_points": round(100 * (acc - ada["adaboost"]["test_accuracy"]), 2),
                      "decision_tree_tuned_test_accuracy": ada["decision_tree_tuned_on_validation"]["test_accuracy"]}
        print(f"  Gradient boosting vs AdaBoost: {100 * (acc - ada['adaboost']['test_accuracy']):+.2f} percentage points")
    else:
        print("  (ada_metrics.json not found -- run adaboost.py to include the AdaBoost comparison)")
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/gb-confusion-matrices.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    bars = plt.bar(names, vals, color=colors)
    for b, v in zip(bars, vals):
        plt.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center")
    plt.ylim(0, max(vals) + 0.1)
    plt.ylabel("Test-set accuracy (3 rating tiers)")
    plt.title("Gradient Boosting vs. AdaBoost (same test films)")
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/gb-model-comparison.png", dpi=160)
    plt.close()

    results = {"baseline_majority_class_accuracy": round(baseline, 4),
               "split_sizes": {"inner_train": len(X_tr), "validation": len(X_val), "test": len(X_test)},
               "best": {"learning_rate": best_lr, "max_depth": best_depth, "trees": best_n, "validation_accuracy": round(val_acc, 4)},
               "overfitting_check": loss_info,
               "grid": grid.to_dict(orient="records"),
               "gradient_boosting": {"test_accuracy": round(float(acc), 4), "confusion_matrix": cm.tolist(),
                                     "report": classification_report(y_test, pred, labels=CLASS_ORDER, output_dict=True)},
               "comparison": comparison}
    with open(f"{DATA_DIR}/gb_metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nDone. Charts -> output/charts/, metrics -> output/data/gb_metrics.json")


if __name__ == "__main__":
    main()
