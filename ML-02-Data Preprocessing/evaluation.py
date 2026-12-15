import os
import pandas as pd
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)
from preprocess import preprocess

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results")


def purity_score(true_label, cluster):
    
    table = pd.crosstab(cluster, true_label)
    return table.max(axis=1).sum() / table.values.sum()


def evaluate_model(X_scaled, true_label, cluster, model_name):
    return {
        "model": model_name,
        "n_clusters": len(set(cluster)),
        "silhouette": silhouette_score(X_scaled, cluster),
        "davies_bouldin": davies_bouldin_score(X_scaled, cluster),
        "calinski_harabasz": calinski_harabasz_score(X_scaled, cluster),
        "ARI": adjusted_rand_score(true_label, cluster),
        "NMI": normalized_mutual_info_score(true_label, cluster),
        "purity": purity_score(true_label, cluster),
    }


if __name__ == "__main__":
    _, X_scaled, _ = preprocess()
    result = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))

    true_stress = result["stress"]


    scores = [
        evaluate_model(X_scaled, true_stress, result["cluster_k3"], "KMeans k=3"),
        evaluate_model(X_scaled, true_stress, result["cluster_k5"], "KMeans k=5"),
    ]
    eval_df = pd.DataFrame(scores).round(4)
    eval_df.to_csv(os.path.join(OUT_DIR, "evaluation.csv"), index=False)

    print("\n=== ตารางประเมินผลการจัดกลุ่ม (Evaluation Metrics) ===")
    print(eval_df.to_string(index=False))


    ct3 = pd.crosstab(result["stress"], result["cluster_k3"])
    ct5 = pd.crosstab(result["stress"], result["cluster_k5"])
    ct3.to_csv(os.path.join(OUT_DIR, "crosstab_k3.csv"))
    ct5.to_csv(os.path.join(OUT_DIR, "crosstab_k5.csv"))

    print("\n=== ตารางไขว้: ป้าย stress จริง vs กลุ่มที่จัดได้ (k=3) ===")
    print(ct3)
    print("\n=== ตารางไขว้: ป้าย stress จริง vs กลุ่มที่จัดได้ (k=5) ===")
    print(ct5)
    print("\nเซฟไฟล์สำเร็จ -> results/evaluation.csv, crosstab_k3.csv, crosstab_k5.csv")