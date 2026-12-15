import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from preprocess import preprocess  
import os
from sklearn.decomposition import PCA
from load_data import load_data




K_MAIN = 3                         
RANDOM_STATE = 42                 


def run_elbow(X_scaled, k_min=2, k_max=10):
    rows = []

    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)  
        labels = model.fit_predict(X_scaled)                               
        sil = silhouette_score(X_scaled, labels)                            
        rows.append([k, model.inertia_, sil])
        print(f"k = {k:2d} | inertia = {model.inertia_:7.2f} | silhouette = {sil:.4f}")
    return pd.DataFrame(rows, columns=["k", "inertia", "silhouette"])


if __name__ == "__main__":

    X, X_scaled, y = preprocess()
    print("ข้อมูลพร้อมเทรน ขนาด:", X_scaled.shape)

    print("\n--- ทดลองหาจำนวนกลุ่ม k (Elbow & Silhouette) ---")
    elbow_df = run_elbow(X_scaled)

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    OUT_DIR = os.path.join(BASE_DIR, "results")
    os.makedirs(OUT_DIR, exist_ok=True)
    elbow_df.to_csv(os.path.join(OUT_DIR, "elbow_result.csv"), index=False)


    print("\n--- เทรน K-Means ตัวจริง (k=3 และ k=5) ---")
    km3 = KMeans(n_clusters=K_MAIN, n_init=10, random_state=RANDOM_STATE)
    cluster_k3 = km3.fit_predict(X_scaled)

    km5 = KMeans(n_clusters=5, n_init=10, random_state=RANDOM_STATE)
    cluster_k5 = km5.fit_predict(X_scaled)


    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)
    print("สัดส่วนข้อมูลที่ PCA เก็บไว้ได้ (PC1, PC2):", pca.explained_variance_ratio_.round(3))


    df_raw = load_data()
    result = pd.DataFrame({
        "stress": y,
        "cluster_k3": cluster_k3,
        "cluster_k5": cluster_k5,
        "pc1": X_pca[:, 0],        
        "pc2": X_pca[:, 1],
    })
    result.to_csv(os.path.join(OUT_DIR, "cluster_result.csv"), index=False)


    scaler = preprocess.__globals__["StandardScaler"]()
    scaler.fit(X)
    centers = scaler.inverse_transform(km3.cluster_centers_)
    centers_df = pd.DataFrame(centers, columns=X.columns)
    centers_df.insert(0, "cluster", range(K_MAIN))
    centers_df.to_csv(os.path.join(OUT_DIR, "cluster_centers.csv"), index=False)

    print("\nจำนวนสมาชิกในแต่ละกลุ่ม (k=3):")
    print(result["cluster_k3"].value_counts().sort_index())
    print("\nเซฟไฟล์สำเร็จ -> results/elbow_result.csv, cluster_result.csv, cluster_centers.csv")