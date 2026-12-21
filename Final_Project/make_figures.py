"""Builds the report figures from results.json (output of fashion_cnn_experiments.py)."""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

R = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "results.json"))
OUT = sys.argv[2] if len(sys.argv) > 2 else "figures"
import os; os.makedirs(OUT, exist_ok=True)

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "axes.titlesize": 11, "axes.titlecolor": INK, "savefig.dpi": 200,
})
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

# Fig 1: workflow diagram
fig, ax = plt.subplots(figsize=(7.5, 1.9)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 2)
steps = ["Load &\nnormalize data", "E1: Baseline\n(30 fixed epochs)", "E2: + Early\nstopping",
         "E3: Hyperband\nsearch", "E4: Retrain best\n+ ReduceLR", "Test-set\nevaluation"]
w = 1.45
for i, s in enumerate(steps):
    x = 0.1 + i * 1.65
    ax.add_patch(FancyBboxPatch((x, 0.55), w, 0.9, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc="#eef5fd", ec=BLUE, lw=1))
    ax.text(x + w / 2, 1.0, s, ha="center", va="center", fontsize=8.5, color=INK)
    if i < len(steps) - 1:
        ax.annotate("", xy=(x + 1.65, 1.0), xytext=(x + w, 1.0),
                    arrowprops=dict(arrowstyle="->", color=INK2, lw=1))
ax.text(5, 0.2, "TensorBoard + CSVLogger record every epoch of every run", ha="center",
        fontsize=8, color=INK2, style="italic")
save(fig, "fig1_workflow")

# Fig 2: baseline overfitting
h = R["E1"]["history"]; ep = np.arange(1, len(h["loss"]) + 1)
fig, axs = plt.subplots(1, 2, figsize=(7.5, 3))
axs[0].plot(ep, h["loss"], color=BLUE, lw=2, label="Training")
axs[0].plot(ep, h["val_loss"], color=ORANGE, lw=2, label="Validation")
best = int(np.argmin(h["val_loss"])) + 1
axs[0].axvline(best, color=INK2, lw=1, ls="--")
axs[0].text(best + 0.5, max(h["val_loss"]) * 0.97, f"lowest val. loss\n(epoch {best})", fontsize=8, color=INK2)
axs[0].set(title="Loss", xlabel="Epoch", ylabel="Cross-entropy loss")
axs[1].plot(ep, h["accuracy"], color=BLUE, lw=2, label="Training")
axs[1].plot(ep, h["val_accuracy"], color=ORANGE, lw=2, label="Validation")
axs[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy")
axs[1].legend(loc="lower right")
save(fig, "fig2_baseline_curves")

# Fig 3: early stopping vs fixed epochs
h2 = R["E2"]["history"]; ep2 = np.arange(1, len(h2["val_loss"]) + 1)
fig, axs = plt.subplots(1, 2, figsize=(7.5, 3), gridspec_kw={"width_ratios": [2, 1]})
axs[0].plot(ep, h["val_loss"], color=ORANGE, lw=2, label="E1: fixed 30 epochs")
axs[0].plot(ep2, h2["val_loss"], color=BLUE, lw=2, label="E2: early stopping")
axs[0].scatter([ep2[-1]], [h2["val_loss"][-1]], s=40, color=BLUE, zorder=3, edgecolor="white", lw=1.5)
axs[0].text(ep2[-1] + 0.6, h2["val_loss"][-1], f"stopped at\nepoch {ep2[-1]}", fontsize=8, color=INK2, va="top")
axs[0].set(title="Validation loss", xlabel="Epoch", ylabel="Cross-entropy loss")
axs[0].legend(loc="upper left")
names = ["E1", "E2"]; times = [R["E1"]["time_s"], R["E2"]["time_s"]]
bars = axs[1].bar(names, times, color=[ORANGE, BLUE], width=0.55)
for b, t in zip(bars, times):
    axs[1].text(b.get_x() + b.get_width() / 2, t, f"{t:.0f}s", ha="center", va="bottom", fontsize=9, color=INK)
axs[1].set(title="Training time", ylabel="Seconds"); axs[1].grid(axis="x", visible=False)
save(fig, "fig3_early_stopping")

# Fig 4: tuner trial scores
sc = sorted([s for s in R["E3"]["all_scores"] if s is not None], reverse=True)
fig, ax = plt.subplots(figsize=(7.5, 2.8))
cols = [BLUE if i == 0 else "#9dc8f7" for i in range(len(sc))]
ax.bar(np.arange(1, len(sc) + 1), sc, color=cols, width=0.8)
ax.set_ylim(min(sc) - 0.02, 1.0 if max(sc) > 0.95 else max(sc) + 0.02)
ax.set(xlabel="Trial (sorted by score)", ylabel="Best validation accuracy",
       title=f"Hyperband: {len(sc)} completed trials")
ax.grid(axis="x", visible=False)
save(fig, "fig4_tuner_trials")

# Fig 5: final model curves
h4 = R["E4"]["history"]; ep4 = np.arange(1, len(h4["loss"]) + 1)
fig, axs = plt.subplots(1, 2, figsize=(7.5, 3))
axs[0].plot(ep4, h4["loss"], color=BLUE, lw=2, label="Training")
axs[0].plot(ep4, h4["val_loss"], color=ORANGE, lw=2, label="Validation")
axs[0].set(title="Loss (tuned model)", xlabel="Epoch", ylabel="Cross-entropy loss")
axs[0].legend(loc="upper right")
if "learning_rate" in h4:
    axs[1].plot(ep4, h4["learning_rate"], color=AQUA, lw=2, drawstyle="steps-post")
    axs[1].set_yscale("log")
    axs[1].set(title="Learning rate (ReduceLROnPlateau)", xlabel="Epoch", ylabel="Learning rate")
save(fig, "fig5_tuned_curves")

# Fig 6: confusion matrix
cm = np.array(R["E4"]["confusion_matrix"])
cmap = LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
fig, ax = plt.subplots(figsize=(6.4, 5.4))
ax.grid(False)
ax.imshow(cm, cmap=cmap)
for i in range(10):
    for j in range(10):
        v = cm[i, j]
        if v:
            ax.text(j, i, v, ha="center", va="center", fontsize=7.5,
                    color="white" if v > cm.max() * 0.5 else INK)
ax.set_xticks(range(10)); ax.set_yticks(range(10))
ax.set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=8); ax.set_yticklabels(CLASSES, fontsize=8)
ax.set(xlabel="Predicted class", ylabel="True class")
for s in ax.spines.values(): s.set_visible(False)
save(fig, "fig6_confusion")

# Fig 7: per-class accuracy
pc = np.array(R["E4"]["per_class_acc"]); order = np.argsort(pc)
fig, ax = plt.subplots(figsize=(7.5, 3))
ax.barh([CLASSES[i] for i in order], pc[order], color=BLUE, height=0.6)
for k, i in enumerate(order):
    ax.text(pc[i] + 0.003, k, f"{pc[i]*100:.1f}%", va="center", fontsize=8, color=INK)
ax.set_xlim(max(0, pc.min() - 0.1), 1.02)
ax.set(xlabel="Test accuracy"); ax.grid(axis="y", visible=False)
save(fig, "fig7_per_class")
print("ok")
