import os
import pandas as pd
import matplotlib.pyplot as plt
from load_data import load_data

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(BASE_DIR, "figures")

STRESS_NAMES = {0: "0: Low Stress", 1: "1: Medium Stress", 2: "2: High Stress"}
COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]


def plot_feature_boxplot():
    df = load_data()
    features = ["eeg_mean", "eeg_std", "eeg_max", "eeg_min"]
    labels = sorted(df["stress"].unique())

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    for i, col in enumerate(features):
        data = [df[df["stress"] == lab][col] for lab in labels]
        axes[i].boxplot(data, tick_labels=[STRESS_NAMES[l] for l in labels])
        axes[i].set_title(f"Distribution of {col}")
    plt.suptitle("EEG Feature Distribution by Stress Level")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "1_feature_boxplot.png"), dpi=150)
    plt.close()


def plot_elbow():
    elbow = pd.read_csv(os.path.join(OUT_DIR, "elbow_result.csv"))

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(elbow["k"], elbow["inertia"], "o-", color="tab:blue", label="Inertia (WCSS)")
    ax1.set_xlabel("Number of clusters (k)")
    ax1.set_ylabel("Inertia (WCSS)", color="tab:blue")

    ax2 = ax1.twinx()
    ax2.plot(elbow["k"], elbow["silhouette"], "s--", color="tab:red", label="Silhouette")
    ax2.set_ylabel("Silhouette score", color="tab:red")

    plt.title("Elbow Method and Silhouette Score")
    fig.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "2_elbow_silhouette.png"), dpi=150)
    plt.close()


def plot_cluster_pca():
    res = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    # ซ้าย: ป้าย stress จริง
    for i, lab in enumerate(sorted(res["stress"].unique())):
        sub = res[res["stress"] == lab]
        axes[0].scatter(sub["pc1"], sub["pc2"], s=15, alpha=0.7, color=COLORS[i], label=STRESS_NAMES[lab])
    axes[0].set_title("True Stress Label (0, 1, 2)")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    axes[0].legend()

    
    for c in sorted(res["cluster_k3"].unique()):
        sub = res[res["cluster_k3"] == c]
        axes[1].scatter(sub["pc1"], sub["pc2"], s=15, alpha=0.7, color=COLORS[c], label=f"Cluster {c}")
    axes[1].set_title("K-Means Clustering Result (k=3)")
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "3_cluster_pca_k3.png"), dpi=150)
    plt.close()


def plot_crosstab(file_name, title, out_name):
    ct = pd.read_csv(os.path.join(OUT_DIR, file_name), index_col=0)

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(ct.values, cmap="Blues")
    ax.set_xticks(range(len(ct.columns)))
    ax.set_xticklabels([f"Cluster {c}" for c in ct.columns])
    ax.set_yticks(range(len(ct.index)))
    ax.set_yticklabels([STRESS_NAMES.get(idx, str(idx)) for idx in ct.index])
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            v = ct.values[i, j]
            color = "white" if v > ct.values.max() / 2 else "black"
            ax.text(j, i, str(v), ha="center", va="center", color=color)
    ax.set_xlabel("K-Means Cluster")
    ax.set_ylabel("True Stress Level")
    ax.set_title(title)
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), dpi=150)
    plt.close()


def plot_evaluation():
    ev = pd.read_csv(os.path.join(OUT_DIR, "evaluation.csv"))
    metrics = ["silhouette", "ARI", "NMI", "purity"]

    fig, ax = plt.subplots(figsize=(8, 5))
    width = 0.35
    x = range(len(metrics))
    for i in range(len(ev)):
        values = ev.loc[i, metrics].values.astype(float)
        pos = [p + i * width for p in x]
        bars = ax.bar(pos, values, width, label=ev.loc[i, "model"])
        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width() / 2, max(v, 0) + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks([p + width / 2 for p in x])
    ax.set_xticklabels(metrics)
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Clustering Evaluation Metrics")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "6_evaluation.png"), dpi=150)
    plt.close()


def plot_tuning():
    best = pd.read_csv(os.path.join(OUT_DIR, "tuning_best_per_k.csv"))
    st = pd.read_csv(os.path.join(OUT_DIR, "tuning_stability.csv"))

    # กราฟเปรียบเทียบ Scaler และ k
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for i, m in enumerate(["silhouette", "ARI", "purity"]):
        for j, scaler in enumerate(["standard", "minmax", "robust"]):
            sub = best[best["scaler"] == scaler]
            axes[i].plot(sub["k"], sub[m], "o-", color=COLORS[j], label=scaler)
        axes[i].set_title(f"{m} by Scaler & k")
        axes[i].set_xlabel("k")
        axes[i].set_xticks(sorted(best["k"].unique()))
        axes[i].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "7_tuning_scaler_k.png"), dpi=150)
    plt.close()

   
    groups, names = [], []
    for init in ["k-means++", "random"]:
        for n_init in [1, 10, 20]:
            groups.append(st[(st["init"] == init) & (st["n_init"] == n_init)])
            names.append(f"{init}\nn_init={n_init}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].boxplot([g["inertia"] for g in groups], tick_labels=names)
    axes[0].set_title("Inertia over 10 Random Seeds (k=3)")
    axes[1].boxplot([g["ARI"] for g in groups], tick_labels=names)
    axes[1].set_title("ARI over 10 Random Seeds (k=3)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "8_tuning_stability.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)

    plot_feature_boxplot()
    plot_elbow()
    plot_cluster_pca()
    plot_crosstab("crosstab_k3.csv", "True Stress vs Cluster (k=3)", "4_crosstab_k3.png")
    plot_crosstab("crosstab_k5.csv", "True Stress vs Cluster (k=5)", "5_crosstab_k5.png")
    plot_evaluation()

    if os.path.exists(os.path.join(OUT_DIR, "tuning_result.csv")):
        plot_tuning()
        plot_crosstab("crosstab_tuned.csv", "True Stress vs Cluster (Tuned k=3)", "9_crosstab_tuned.png")

    print("วาดกราฟทั้งหมดสำเร็จ! ตรวจสอบรูปได้ที่โฟลเดอร์:", FIG_DIR)