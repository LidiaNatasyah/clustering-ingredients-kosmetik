"""
Pemodelan Clustering Ekstraksi Ingredients Produk Skincare Menggunakan Pendekatan K-Means
==========================================================================================
Fokus khusus pada kategori 'Skincare' untuk mengelompokkan tipe formulasi & bahan aktif
(mis. Hydrating, Exfoliating/Acid, Sunscreen/UV Filter, Cleanser, Botanical Oil, Silicone/Primer),
serta fitur pencarian produk alternatif (dupe finder) berbasis kemiripan ingredients.
"""

import ast
import os
import re
import warnings

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import Normalizer

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")


# ==============================================================================
# 1. LOAD DATASET & FILTER KHUSUS SKINCARE
# ==============================================================================
DATA_PATH = "product_info.csv"
OUTPUT_DIR = "outputs_skincare"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("1. Memuat dataset dan memfilter khusus kategori Skincare...")
df_raw = pd.read_csv(DATA_PATH)
df_skin = df_raw[df_raw["primary_category"] == "Skincare"].copy()
print(f"   Total produk Skincare awal: {len(df_skin)}")
print(f"   Missing value 'ingredients' pada Skincare: {df_skin['ingredients'].isnull().sum()}")
print("\n   Distribusi secondary_category (Skincare):")
print(df_skin["secondary_category"].value_counts().to_string())


# ==============================================================================
# 2. DATA CLEANING & PREPROCESSING EKSTRAKSI INGREDIENTS
# ==============================================================================
print("\n2. Membersihkan dan mengekstrak ingredients Skincare...")

df = df_skin.dropna(subset=["ingredients"]).drop_duplicates(subset=["product_id"]).copy()
df = df.reset_index(drop=True)

NOISE_PATTERNS = [
    r"\bmay contain\b.*",
    r"\bpeut contenir\b.*",
    r"\bactive ingredients?\b:?",
    r"\binactive ingredients?\b:?",
    r"\bother ingredients?\b:?",
    r"\bingredients?\b:?",
    r"\(\+/-\)",
    r"\*+",
]


def parse_and_clean_ingredients(raw_val: str) -> list[str]:
    """Parse string list ingredients menjadi daftar token bahan INCI yang bersih."""
    if not isinstance(raw_val, str) or not raw_val.strip():
        return []

    try:
        parsed = ast.literal_eval(raw_val)
        text = ", ".join(str(item) for item in parsed) if isinstance(parsed, list) else str(parsed)
    except (ValueError, SyntaxError):
        text = raw_val

    text = text.lower()
    text = re.sub(r"\([^)]*\)", "", text)
    text = re.sub(r"\[[^\]]*\]", "", text)

    for pattern in NOISE_PATTERNS:
        text = re.sub(pattern, " ", text)

    cleaned_tokens = []
    for item in re.split(r"[,;]+", text):
        item = re.sub(r"[^a-z0-9\s\-/]", " ", item)
        item = re.sub(r"\s+", " ", item).strip(" -/.")
        if len(item) < 2 or len(item) > 60 or item.isdigit():
            continue
        cleaned_tokens.append(item.replace(" ", "_"))

    return cleaned_tokens


df["ingredient_tokens"] = df["ingredients"].apply(parse_and_clean_ingredients)
df["ingredient_count"] = df["ingredient_tokens"].apply(len)
df = df[df["ingredient_count"] >= 2].reset_index(drop=True)
df["ingredients_clean"] = df["ingredient_tokens"].apply(lambda tokens: " ".join(tokens))

print(f"   Ukuran dataset Skincare setelah cleaning: {len(df)} produk")
print(
    f"   Rata-rata jumlah ingredients per produk: {df['ingredient_count'].mean():.1f} "
    f"(median: {df['ingredient_count'].median():.0f}, max: {df['ingredient_count'].max()})"
)


# ==============================================================================
# 3. EKSTRAKSI FITUR DENGAN TF-IDF
# ==============================================================================
print("\n3. Ekstraksi fitur TF-IDF (fokus bahan aktif & pembeda formulasi)...")

tfidf_vectorizer = TfidfVectorizer(
    token_pattern=r"(?u)\b[a-z0-9_/\-]+\b",
    min_df=5,           # Muncul minimal di 5 produk skincare
    max_df=0.75,        # Abaikan bahan universal yang muncul di >75% produk (mis. water/glycerin)
    sublinear_tf=True,
)

X_tfidf = tfidf_vectorizer.fit_transform(df["ingredients_clean"])
feature_names = np.array(tfidf_vectorizer.get_feature_names_out())
print(f"   Dimensi matriks TF-IDF: {X_tfidf.shape[0]} produk x {X_tfidf.shape[1]} fitur ingredients")

mean_tfidf = np.asarray(X_tfidf.mean(axis=0)).ravel()
top_idx = mean_tfidf.argsort()[::-1][:15]
print("\n   Top 15 Ingredients pembeda pada Skincare (Mean TF-IDF):")
for rank, idx in enumerate(top_idx, 1):
    print(f"   {rank:2d}. {feature_names[idx]:35s} (mean TF-IDF: {mean_tfidf[idx]:.4f})")


# ==============================================================================
# 4. REDUKSI DIMENSI (TruncatedSVD) + NORMALISASI L2
# ==============================================================================
print("\n4. Reduksi dimensi dengan TruncatedSVD (LSA) + Normalisasi L2...")
n_components = min(80, X_tfidf.shape[1] - 1)
svd = TruncatedSVD(n_components=n_components, random_state=42)
X_svd = svd.fit_transform(X_tfidf)

normalizer = Normalizer(copy=False)
X_features = normalizer.fit_transform(X_svd).astype(np.float32)

explained_var = svd.explained_variance_ratio_.sum() * 100
print(f"   Dimensi fitur setelah SVD: {X_features.shape} (Total varians dijelaskan: {explained_var:.2f}%)")


# ==============================================================================
# 5. PENENTUAN JUMLAH CLUSTER OPTIMAL (ELBOW & SILHOUETTE)
# ==============================================================================
print("\n5. Mencari jumlah cluster optimal (k = 2 s.d. 10)...")
k_range = range(2, 11)
inertias = []
silhouette_scores = []
db_scores = []

for k in k_range:
    km = KMeans(n_clusters=k, init="k-means++", n_init=15, max_iter=300, random_state=42)
    labels = km.fit_predict(X_features)
    inertias.append(km.inertia_)
    sil = silhouette_score(X_features, labels, sample_size=min(1500, len(X_features)), random_state=42)
    db = davies_bouldin_score(X_features, labels)
    silhouette_scores.append(sil)
    db_scores.append(db)
    print(f"   k={k:2d} | Inertia: {km.inertia_:8.2f} | Silhouette: {sil:.4f} | Davies-Bouldin: {db:.4f}")

best_k = list(k_range)[int(np.argmax(silhouette_scores))]
print(f"\n   -> Rekomendasi k optimal berdasarkan Silhouette Score tertinggi: k = {best_k}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(list(k_range), inertias, marker="o", linewidth=2, color="#1f77b4")
axes[0].set_title("Elbow Method — Skincare Ingredients", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Jumlah Cluster (k)")
axes[0].set_ylabel("Inertia (WCSS)")
axes[0].set_xticks(list(k_range))

axes[1].plot(list(k_range), silhouette_scores, marker="s", linewidth=2, color="#2ca02c")
axes[1].axvline(best_k, color="red", linestyle="--", label=f"Best k = {best_k}")
axes[1].set_title("Silhouette Score — Skincare Ingredients", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Jumlah Cluster (k)")
axes[1].set_ylabel("Silhouette Score")
axes[1].set_xticks(list(k_range))
axes[1].legend()

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "01_skincare_elbow_silhouette.png"), dpi=150)
plt.close()


# ==============================================================================
# 6. PEMODELAN FINAL K-MEANS & EVALUASI
# ==============================================================================
print(f"\n6. Melatih model final K-Means Skincare dengan k = {best_k}...")
kmeans_final = KMeans(n_clusters=best_k, init="k-means++", n_init=20, max_iter=500, random_state=42)
df["cluster"] = kmeans_final.fit_predict(X_features)

final_sil = silhouette_score(X_features, df["cluster"], sample_size=min(2000, len(X_features)), random_state=42)
final_db = davies_bouldin_score(X_features, df["cluster"])
final_ch = calinski_harabasz_score(X_features, df["cluster"])

print(f"   Evaluasi Model Final (k={best_k}):")
print(f"   - Silhouette Score        : {final_sil:.4f}")
print(f"   - Davies-Bouldin Index    : {final_db:.4f}")
print(f"   - Calinski-Harabasz Index : {final_ch:.2f}")
print("\n   Distribusi jumlah produk per cluster:")
print(df["cluster"].value_counts().sort_index().to_string())


# ==============================================================================
# 7. PROFILING TIAP CLUSTER SKINCARE
# ==============================================================================
print("\n7. Profiling setiap cluster Skincare (Top Ingredients & Secondary Category):")

cluster_profiles = []
for c in range(best_k):
    mask = (df["cluster"] == c).values
    cluster_tfidf_mean = np.asarray(X_tfidf[mask].mean(axis=0)).ravel()
    top_indices = cluster_tfidf_mean.argsort()[::-1][:10]
    top_ingredients = [feature_names[i].replace("_", " ") for i in top_indices]

    top_sec_cat = df.loc[mask, "secondary_category"].value_counts().head(3).to_dict()
    avg_price = df.loc[mask, "price_usd"].mean()
    avg_rating = df.loc[mask, "rating"].mean()

    cluster_profiles.append({
        "cluster": c,
        "jumlah_produk": int(mask.sum()),
        "top_ingredients": ", ".join(top_ingredients),
        "top_subkategori": str(top_sec_cat),
        "rata2_harga_usd": round(avg_price, 2),
        "rata2_rating": round(avg_rating, 2),
    })

    print(f"\n   [Cluster {c}] ({mask.sum()} produk | Avg Price: ${avg_price:.2f} | Avg Rating: {avg_rating:.2f})")
    print(f"   - Subkategori dominan : {top_sec_cat}")
    print(f"   - Top 10 Ingredients  : {', '.join(top_ingredients)}")

pd.DataFrame(cluster_profiles).to_csv(os.path.join(OUTPUT_DIR, "skincare_cluster_profiles.csv"), index=False)


# ==============================================================================
# 8. VISUALISASI HASIL CLUSTERING SKINCARE
# ==============================================================================
print("\n8. Membuat visualisasi hasil clustering Skincare...")

svd_2d = TruncatedSVD(n_components=2, random_state=42)
coords_2d = svd_2d.fit_transform(X_features)
df["svd_x"] = coords_2d[:, 0]
df["svd_y"] = coords_2d[:, 1]

plt.figure(figsize=(10, 7))
palette = sns.color_palette("tab10", n_colors=best_k)
sns.scatterplot(
    data=df, x="svd_x", y="svd_y", hue="cluster",
    palette=palette, alpha=0.7, s=30, edgecolor=None
)
plt.title(f"Visualisasi 2D Cluster Ingredients Skincare (K-Means, k={best_k})", fontsize=13, fontweight="bold")
plt.xlabel("Komponen SVD 1")
plt.ylabel("Komponen SVD 2")
plt.legend(title="Cluster", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "02_skincare_scatter_2d.png"), dpi=150)
plt.close()

ct = pd.crosstab(df["cluster"], df["secondary_category"], normalize="index") * 100
plt.figure(figsize=(13, max(4, best_k * 0.75)))
sns.heatmap(ct, annot=True, fmt=".1f", cmap="YlGnBu", cbar_kws={"label": "Persentase (%)"})
plt.title("Proporsi Subkategori Skincare (%) pada Setiap Cluster", fontsize=13, fontweight="bold")
plt.xlabel("Secondary Category (Skincare)")
plt.ylabel("Cluster")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "03_skincare_category_heatmap.png"), dpi=150)
plt.close()


# ==============================================================================
# 9. SIMPAN HASIL & FITUR REKOMENDASI PRODUK ALTERNATIF (DUPE FINDER)
# ==============================================================================
output_csv = os.path.join(OUTPUT_DIR, "skincare_clustered.csv")
cols_to_save = [
    "product_id", "product_name", "brand_name", "secondary_category",
    "tertiary_category", "price_usd", "rating", "ingredient_count", "cluster"
]
df[cols_to_save].to_csv(output_csv, index=False)
print(f"\n9. Dataset Skincare terklaster disimpan ke: {output_csv}")


def find_similar_skincare_dupes(product_index: int, top_n: int = 5) -> pd.DataFrame:
    """Mencari produk skincare dengan komposisi ingredients paling mirip dalam cluster yang sama."""
    target_cluster = df.loc[product_index, "cluster"]
    same_cluster_idx = df.index[df["cluster"] == target_cluster].tolist()
    sims = cosine_similarity(X_tfidf[product_index], X_tfidf[same_cluster_idx]).ravel()

    results = []
    for idx, sim in sorted(zip(same_cluster_idx, sims), key=lambda x: x[1], reverse=True):
        if idx == product_index:
            continue
        results.append({
            "product_name": df.loc[idx, "product_name"],
            "brand_name": df.loc[idx, "brand_name"],
            "secondary_category": df.loc[idx, "secondary_category"],
            "price_usd": df.loc[idx, "price_usd"],
            "similarity_pct": round(float(sim) * 100, 1),
        })
        if len(results) >= top_n:
            break
    return pd.DataFrame(results)


# Contoh uji Dupe Finder pada produk pertama yang harganya > $80
sample_idx = int(df[df["price_usd"] > 80].index[0])
print(
    f"\n   Contoh Dupe Finder untuk: '{df.loc[sample_idx, 'product_name']}' "
    f"(${df.loc[sample_idx, 'price_usd']:.2f} | Cluster {df.loc[sample_idx, 'cluster']}):"
)
print(find_similar_skincare_dupes(sample_idx, top_n=3).to_string(index=False))
print("\nSelesai!")
