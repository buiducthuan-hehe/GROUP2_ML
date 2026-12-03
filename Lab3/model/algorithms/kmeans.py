"""Phân cụm khách hàng trên dữ liệu sạch của thành viên A."""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from Lab3.config import FEATURE_COLUMNS, RANDOM_STATE
from Lab3.paths import CLEAN_DATA_PATH, EVAL_RESULT_DIR, FIGURES_DIR


def prepare_kmeans_data():
    customers = pd.read_csv(CLEAN_DATA_PATH)
    scaler = StandardScaler()
    values = scaler.fit_transform(customers[FEATURE_COLUMNS])
    features = pd.DataFrame(values, columns=FEATURE_COLUMNS, index=customers.index)
    return customers, features, scaler


def fit_kmeans(features, k):
    return KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(features)


def evaluate_k_values(features):
    rows = []
    upper = min(10, len(features) - 1, len(features.drop_duplicates()))
    for k in range(2, upper + 1):
        model = fit_kmeans(features, k)
        rows.append({
            "K": k,
            "Inertia": model.inertia_,
            "Silhouette": silhouette_score(features, model.labels_),
        })
    if not rows:
        raise ValueError("Cần ít nhất 3 khách hàng với ít nhất 2 tập giá trị khác nhau.")
    return pd.DataFrame(rows)


def plot_scores(scores, chosen_k):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, metric, title in zip(axes, ["Inertia", "Silhouette"],
                                 ["Phương pháp Elbow", "Điểm Silhouette"]):
        ax.plot(scores["K"], scores[metric], marker="o")
        ax.axvline(chosen_k, color="darkorange", linestyle="--", label=f"K = {chosen_k}")
        ax.set(xlabel="Số cụm K", ylabel=metric, title=title, xticks=scores["K"])
        ax.legend()
    return fig


def run_analysis():
    customers, features, scaler = prepare_kmeans_data()
    scores = evaluate_k_values(features)
    chosen_k = int(scores.loc[scores["Silhouette"].idxmax(), "K"])
    model = fit_kmeans(features, chosen_k)
    assignments = customers.assign(cluster=model.labels_)
    centers = pd.DataFrame(scaler.inverse_transform(model.cluster_centers_),
                           columns=features.columns)
    centers.index.name = "cluster"
    centers["customer_count"] = assignments.groupby("cluster").size()

    output = EVAL_RESULT_DIR
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    scaled = features.copy()
    scaled.insert(0, "customer_id", customers["customer_id"])
    scaled.to_csv(CLEAN_DATA_PATH.parent / "customers_scaled.csv", index=False)
    scores.to_csv(output / "k_scores.csv", index=False)
    assignments.to_csv(output / "customer_clusters.csv", index=False)
    centers.to_csv(output / "cluster_centers.csv")
    fig = plot_scores(scores, chosen_k)
    fig.savefig(FIGURES_DIR / "elbow_silhouette.png", dpi=160)
    plt.close(fig)
    return scores, chosen_k, assignments, centers


if __name__ == "__main__":
    scores, chosen_k, assignments, centers = run_analysis()
    print(scores.round(4).to_string(index=False))
    print(f"Đã chọn K = {chosen_k}")
    print(centers.round(2))
    print("Đã lưu kết quả vào Lab3/report/eval_result và Lab3/report/figures.")
