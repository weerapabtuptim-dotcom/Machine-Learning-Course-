import os
import time
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score
from load_data import load_data
from evaluation import purity_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results")
RANDOM_STATE = 42

FEATURES = ["eeg_mean", "eeg_std", "eeg_max", "eeg_min"]
K_LIST = [2, 3, 4, 5, 6]
INIT_LIST = ["k-means++", "random"]
N_INIT_LIST = [1, 10, 20]
MAX_ITER_LIST = [10, 100, 300]
ALGORITHM_LIST = ["lloyd", "elkan"]
SCALER_LIST = ["standard", "minmax", "robust"]


def get_scaler(name):
    if name == "standard":
        return StandardScaler()
    if name == "minmax":
        return MinMaxScaler()
    return RobustScaler()


def run_one(X, true_stress, k, init, n_init, max_iter, algorithm, seed):
    start = time.time()
    model = KMeans(
        n_clusters=k,
        init=init,
        n_init=n_init,
        max_iter=max_iter,
        algorithm=algorithm,
        random_state=seed,
    )
    cluster = model.fit_predict(X)
    used_time = time.time() - start

    return {
        "inertia": model.inertia_,
        "n_iter": model.n_iter_,
        "time_sec": used_time,
        "silhouette": silhouette_score(X, cluster),
        "ARI": adjusted_rand_score(true_stress, cluster),
        "NMI": normalized_mutual_info_score(true_stress, cluster),
        "purity": purity_score(true_stress, cluster),
    }, cluster


if __name__ == "__main__":
    df = load_data()
    X_raw = df[FEATURES]
    true_stress = df["stress"]

    
    X_scaled = {}
    for s in SCALER_LIST:
        X_scaled[s] = get_scaler(s).fit_transform(X_raw)

   
    print("=== การทดลองที่ 1: Grid Search ===")
    rows = []
    total = len(SCALER_LIST) * len(K_LIST) * len(INIT_LIST) * len(N_INIT_LIST) * len(MAX_ITER_LIST) * len(ALGORITHM_LIST)
    count = 0
    for scaler in SCALER_LIST:
        for k in K_LIST:
            for init in INIT_LIST:
                for n_init in N_INIT_LIST:
                    for max_iter in MAX_ITER_LIST:
                        for algorithm in ALGORITHM_LIST:
                            score, _ = run_one(
                                X_scaled[scaler], true_stress,
                                k, init, n_init, max_iter, algorithm, RANDOM_STATE
                            )
                            row = {
                                "scaler": scaler, "k": k, "init": init,
                                "n_init": n_init, "max_iter": max_iter, "algorithm": algorithm
                            }
                            row.update(score)
                            rows.append(row)
                            count += 1
        print(f"Scaler {scaler} เสร็จสิ้น ({count}/{total})")

    tuning = pd.DataFrame(rows).round(4)
    tuning.to_csv(os.path.join(OUT_DIR, "tuning_result.csv"), index=False)

  
    sorted_tuning = tuning.sort_values(["silhouette", "n_init", "max_iter"], ascending=False)
    best_per_k = sorted_tuning.drop_duplicates(["scaler", "k"]).sort_values(["scaler", "k"]).reset_index(drop=True)
    best_per_k.to_csv(os.path.join(OUT_DIR, "tuning_best_per_k.csv"), index=False)

    print("\n--- ค่าที่ดีที่สุดของแต่ละ Scaler และ k (วัดจาก Silhouette) ---")
    show_cols = ["scaler", "k", "init", "n_init", "max_iter", "algorithm", "silhouette", "ARI", "purity"]
    print(best_per_k[show_cols].to_string(index=False))

   
    print("\n=== การทดลองที่ 2: Stability Test (10 seeds, standard, k=3) ===")
    rows = []
    for init in INIT_LIST:
        for n_init in N_INIT_LIST:
            for seed in range(10):
                score, _ = run_one(X_scaled["standard"], true_stress, 3, init, n_init, 300, "lloyd", seed)
                row = {"init": init, "n_init": n_init, "seed": seed}
                row.update(score)
                rows.append(row)
    stability = pd.DataFrame(rows).round(4)
    stability.to_csv(os.path.join(OUT_DIR, "tuning_stability.csv"), index=False)

    summary = stability.groupby(["init", "n_init"]).agg(
        inertia_mean=("inertia", "mean"), inertia_std=("inertia", "std"),
        silhouette_mean=("silhouette", "mean"), silhouette_std=("silhouette", "std"),
        ARI_mean=("ARI", "mean"), ARI_std=("ARI", "std"),
    ).round(4)
    print(summary)


    tuned = best_per_k[(best_per_k["scaler"] == "standard") & (best_per_k["k"] == 3)].iloc[0]
    _, cluster = run_one(
        X_scaled["standard"], true_stress, 3, tuned["init"],
        int(tuned["n_init"]), int(tuned["max_iter"]), tuned["algorithm"], RANDOM_STATE
    )

    base = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))
    result = base[["stress", "pc1", "pc2"]].copy()
    result["cluster_tuned"] = cluster
    result.to_csv(os.path.join(OUT_DIR, "cluster_result_tuned.csv"), index=False)

    ct = pd.crosstab(result["stress"], result["cluster_tuned"])
    ct.to_csv(os.path.join(OUT_DIR, "crosstab_tuned.csv"))
    print("\nเซฟไฟล์ผลจูนทั้งหมดลง results/ สำเร็จ!")