"""
Pemodelan Clustering Ekstraksi Ingredients Kosmetik Menggunakan Pendekatan K-Means
==================================================================================
Pipeline lengkap:
1. Load Dataset & Exploratory Data Analysis (EDA)
2. Data Cleaning & Preprocessing Ekstraksi Ingredients (INCI)
3. Ekstraksi Fitur dengan TF-IDF
4. Reduksi Dimensi dengan TruncatedSVD (LSA) + Normalisasi L2
5. Penentuan Jumlah Cluster Optimal (Elbow Method & Silhouette Score)
6. Pemodelan K-Means Clustering & Evaluasi (Silhouette, Davies-Bouldin, Calinski-Harabasz)
7. Interpretasi & Profiling Cluster (Top Ingredients & Kategori Produk)
8. Visualisasi Hasil Clustering
9. Ekspor Hasil & Fungsi Prediksi Produk Baru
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
from sklearn.preprocessing import Normalizer

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")


# ==============================================================================
# 1. LOAD DATASET & EXPLORATORY DATA ANALYSIS (EDA)
# ==============================================================================
DATA_PATH = "product_info.csv"
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("1. Memuat dataset...")
df_raw = pd.read_csv(DATA_PATH)
print(f"   Ukuran dataset awal: {df_raw.shape[0]} baris, {df_raw.shape[1]} kolom")
print(f"   Jumlah missing value pada 'ingredients': {df_raw['ingredients'].isnull().sum()}")
print("\n   Distribusi primary_category:")
print(df_raw["primary_category"].value_counts().to_string())


# ==============================================================================
# 2. DATA CLEANING & PREPROCESSING EKSTRAKSI INGREDIENTS
# ==============================================================================
print("\n2. Membersihkan dan mengekstrak ingredients...")

# Hapus data tanpa ingredients & duplikat product_id
df = df_raw.dropna(subset=["ingredients"]).drop_duplicates(subset=["product_id"]).copy()
df = df.reset_index(drop=True)

# Pola noise umum pada daftar ingredients kosmetik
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
    """Parse string list ingredients menjadi daftar token bahan yang bersih."""
    if not isinstance(raw_val, str) or not raw_val.strip():
        return []

    # Kolom ingredients disimpan sebagai representasi list Python, mis. "['Aqua, Glycerin']"
    try:
        parsed = ast.literal_eval(raw_val)
        if isinstance(parsed, list):
            text = ", ".join(str(item) for item in parsed)
        else:
            text = str(parsed)
    except (ValueError, SyntaxError):
        text = raw_val

    text = text.lower()

    # Hapus keterangan di dalam tanda kurung agar nama bahan lebih konsisten,
    # mis. "water (aqua, eau)" -> "water", "oryza sativa (rice) bran extract" -> "oryza sativa bran extract"
    text = re.sub(r"\([^)]*\)", "", text)
    text = re.sub(r"\[[^\]]*\]", "", text)

    for pattern in NOISE_PATTERNS:
        text = re.sub(pattern, " ", text)

    # Pisahkan berdasarkan koma atau titik koma menjadi masing-masing ingredient
    raw_items = re.split(r"[,;]+", text)

    cleaned_tokens = []
    for item in raw_items:
        # Hapus karakter selain huruf, angka, spasi, tanda hubung, dan garis miring
        item = re.sub(r"[^a-z0-9\s\-/]", " ", item)
        # Rapikan spasi berlebih
        item = re.sub(r"\s+", " ", item).strip(" -/.")

        # Filter token yang terlalu pendek/panjang atau hanya angka
        if len(item) < 2 or len(item) > 60 or item.isdigit():
            continue

        # Abaikan label varian parfum/shade yang berakhiran titik dua sebelumnya (mis. "capri eau de parfum")
        if "eau de parfum" in item and len(item.split()) <= 5:
            continue

        # Satukan frasa satu ingredient dengan underscore agar tidak terpecah oleh TF-IDF
        token = item.replace(" ", "_")
        cleaned_tokens.append(token)

    return cleaned_tokens


df["ingredient_tokens"] = df["ingredients"].apply(parse_and_clean_ingredients)
df["ingredient_count"] = df["ingredient_tokens"].apply(len)

# Buang produk yang setelah dibersihkan tidak memiliki token ingredient valid
df = df[df["ingredient_count"] >= 2].reset_index(drop=True)
df["ingredients_clean"] = df["ingredient_tokens"].apply(lambda tokens: " ".join(tokens))

print(f"   Ukuran dataset setelah cleaning: {df.shape[0]} produk")
print(
    f"   Rata-rata jumlah ingredients per produk: {df['ingredient_count'].mean():.1f} "
    f"(median: {df['ingredient_count'].median():.0f}, max: {df['ingredient_count'].max()})"
)


# ==============================================================================
# 3. EKSTRAKSI FITUR DENGAN TF-IDF
# ==============================================================================
print("\n3. Ekstraksi fitur menggunakan TF-IDF...")

# Token sudah dipisahkan spasi dengan format 'nama_ingredient', sehingga token_pattern mengambil token utuh
tfidf_vectorizer = TfidfVectorizer(
    token_pattern=r"(?u)\b[a-z0-9_/\-]+\b",
    min_df=5,          # Abaikan bahan yang muncul di < 5 produk (noise/typo)
    max_df=0.85,       # Abaikan bahan yang terlalu umum di > 85% produk
    sublinear_tf=True, # Gunakan 1 + log(tf) agar pengulangan bahan tidak mendominasi berlebihan
)

X_tfidf = tfidf_vectorizer.fit_transform(df["ingredients_clean"])
feature_names = np.array(tfidf_vectorizer.get_feature_names_out())
print(f"   Dimensi matriks TF-IDF: {X_tfidf.shape[0]} produk x {X_tfidf.shape[1]} fitur ingredients")

# Top 15 ingredients berdasarkan rata-rata skor TF-IDF
mean_tfidf = np.asarray(X_tfidf.mean(axis=0)).ravel()
top_idx = mean_tfidf.argsort()[::-1][:15]
print("\n   Top 15 Ingredients berdasarkan rata-rata skor TF-IDF:")
for rank, idx in enumerate(top_idx, 1):
    print(f"   {rank:2d}. {feature_names[idx]:35s} (mean TF-IDF: {mean_tfidf[idx]:.4f})")


# ==============================================================================
# 4. REDUKSI DIMENSI (TruncatedSVD / LSA) + NORMALISASI L2
# ==============================================================================
print("\n4. Reduksi dimensi dengan TruncatedSVD (LSA) sebelum K-Means...")
# Matriks TF-IDF bersifat sparse dan berdimensi tinggi.
# Reduksi ke 30 komponen + Normalisasi L2 membantu K-Means menghindari curse of dimensionality
# serta membuat jarak Euclidean setara dengan Cosine Similarity.
n_components = min(30, X_tfidf.shape[1] - 1)
svd = TruncatedSVD(n_components=n_components, random_state=42)
X_svd = svd.fit_transform(X_tfidf)

normalizer = Normalizer(copy=False)
X_features = normalizer.fit_transform(X_svd).astype(np.float32)

explained_var = svd.explained_variance_ratio_.sum() * 100
print(f"   Dimensi fitur setelah SVD: {X_features.shape} (Total varians dijelaskan: {explained_var:.2f}%)")


# ==============================================================================
# 5. PENENTUAN JUMLAH CLUSTER OPTIMAL (ELBOW & SILHOUETTE)
# ==============================================================================
print("\n5. Mencari jumlah cluster optimal (k = 2 s.d. 12)...")
k_range = range(2, 13)
inertias = []
silhouette_scores = []
db_scores = []

for k in k_range:
    km = KMeans(n_clusters=k, init="k-means++", n_init=10, max_iter=300, random_state=42)
    labels = km.fit_predict(X_features)
    inertias.append(km.inertia_)
    sil = silhouette_score(X_features, labels, sample_size=min(1500, len(X_features)), random_state=42)
    db = davies_bouldin_score(X_features, labels)
    silhouette_scores.append(sil)
    db_scores.append(db)
    print(f"   k={k:2d} | Inertia: {km.inertia_:8.2f} | Silhouette: {sil:.4f} | Davies-Bouldin: {db:.4f}")

# Pilih k dengan Silhouette Score tertinggi sebagai rekomendasi awal
best_k = list(k_range)[int(np.argmax(silhouette_scores))]
print(f"\n   -> Rekomendasi k optimal berdasarkan Silhouette Score tertinggi: k = {best_k}")

# Plot Elbow Method & Silhouette Score
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(list(k_range), inertias, marker="o", linewidth=2, color="#1f77b4")
axes[0].set_title("Elbow Method (Inertia vs Jumlah Cluster)", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Jumlah Cluster (k)")
axes[0].set_ylabel("Inertia (WCSS)")
axes[0].set_xticks(list(k_range))

axes[1].plot(list(k_range), silhouette_scores, marker="s", linewidth=2, color="#2ca02c")
axes[1].axvline(best_k, color="red", linestyle="--", label=f"Best k = {best_k}")
axes[1].set_title("Silhouette Score vs Jumlah Cluster", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Jumlah Cluster (k)")
axes[1].set_ylabel("Silhouette Score")
axes[1].set_xticks(list(k_range))
axes[1].legend()

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "01_elbow_silhouette.png"), dpi=150)
plt.close()


# ==============================================================================
# 6. PEMODELAN FINAL K-MEANS & EVALUASI
# ==============================================================================
print(f"\n6. Melatih model final K-Means dengan k = {best_k}...")
kmeans_final = KMeans(n_clusters=best_k, init="k-means++", n_init=20, max_iter=500, random_state=42)
df["cluster"] = kmeans_final.fit_predict(X_features)

final_sil = silhouette_score(X_features, df["cluster"])
final_db = davies_bouldin_score(X_features, df["cluster"])
final_ch = calinski_harabasz_score(X_features, df["cluster"])

print(f"   Evaluasi Model Final (k={best_k}):")
print(f"   - Silhouette Score        : {final_sil:.4f} (semakin mendekati 1 semakin baik)")
print(f"   - Davies-Bouldin Index    : {final_db:.4f} (semakin kecil semakin baik)")
print(f"   - Calinski-Harabasz Index : {final_ch:.2f} (semakin besar semakin baik)")
print("\n   Distribusi jumlah produk per cluster:")
print(df["cluster"].value_counts().sort_index().to_string())


# ==============================================================================
# 7. INTERPRETASI & PROFILING CLUSTER
# ==============================================================================
print("\n7. Profiling setiap cluster (Top Ingredients & Kategori Dominan):")

cluster_profiles = []
for c in range(best_k):
    mask = (df["cluster"] == c).values
    cluster_tfidf_mean = np.asarray(X_tfidf[mask].mean(axis=0)).ravel()
    top_indices = cluster_tfidf_mean.argsort()[::-1][:10]
    top_ingredients = [feature_names[i].replace("_", " ") for i in top_indices]

    top_cat = df.loc[mask, "primary_category"].value_counts().head(3).to_dict()
    avg_price = df.loc[mask, "price_usd"].mean()
    avg_rating = df.loc[mask, "rating"].mean()

    cluster_profiles.append({
        "cluster": c,
        "jumlah_produk": int(mask.sum()),
        "top_ingredients": ", ".join(top_ingredients),
        "top_kategori": str(top_cat),
        "rata2_harga_usd": round(avg_price, 2),
        "rata2_rating": round(avg_rating, 2),
    })

    print(f"\n   [Cluster {c}] ({mask.sum()} produk | Avg Price: ${avg_price:.2f} | Avg Rating: {avg_rating:.2f})")
    print(f"   - Kategori dominan : {top_cat}")
    print(f"   - Top 10 Ingredients: {', '.join(top_ingredients)}")

profile_df = pd.DataFrame(cluster_profiles)
profile_df.to_csv(os.path.join(OUTPUT_DIR, "cluster_profiles.csv"), index=False)


# ==============================================================================
# 8. VISUALISASI HASIL CLUSTERING
# ==============================================================================
print("\n8. Membuat visualisasi hasil clustering...")

# 8a. Scatter Plot 2D (Proyeksi 2 komponen utama SVD)
svd_2d = TruncatedSVD(n_components=2, random_state=42)
coords_2d = svd_2d.fit_transform(X_features)
df["svd_x"] = coords_2d[:, 0]
df["svd_y"] = coords_2d[:, 1]

plt.figure(figsize=(10, 7))
palette = sns.color_palette("tab10", n_colors=best_k)
sns.scatterplot(
    data=df,
    x="svd_x",
    y="svd_y",
    hue="cluster",
    palette=palette,
    alpha=0.65,
    s=25,
    edgecolor=None,
)
plt.title(f"Visualisasi Cluster Ingredients Kosmetik (K-Means, k={best_k})", fontsize=13, fontweight="bold")
plt.xlabel("Komponen SVD 1")
plt.ylabel("Komponen SVD 2")
plt.legend(title="Cluster", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "02_cluster_scatter_2d.png"), dpi=150)
plt.close()

# 8b. Heatmap Proporsi Kategori Produk vs Cluster
ct = pd.crosstab(df["cluster"], df["primary_category"], normalize="index") * 100
plt.figure(figsize=(12, max(4, best_k * 0.7)))
sns.heatmap(ct, annot=True, fmt=".1f", cmap="YlGnBu", cbar_kws={"label": "Persentase (%)"})
plt.title("Proporsi Primary Category (%) pada Setiap Cluster", fontsize=13, fontweight="bold")
plt.xlabel("Primary Category")
plt.ylabel("Cluster")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "03_cluster_category_heatmap.png"), dpi=150)
plt.close()


# ==============================================================================
# 9. SIMPAN HASIL & CONTOH PREDIKSI PRODUK BARU
# ==============================================================================
output_csv = os.path.join(OUTPUT_DIR, "product_clustered.csv")
cols_to_save = [
    "product_id", "product_name", "brand_name", "primary_category",
    "secondary_category", "price_usd", "rating", "ingredient_count", "cluster"
]
df[cols_to_save].to_csv(output_csv, index=False)
print(f"\n9. Dataset hasil clustering disimpan ke: {output_csv}")


def predict_ingredient_cluster(new_ingredients_text: str) -> int:
    """Memprediksi cluster untuk daftar ingredients produk kosmetik baru."""
    tokens = parse_and_clean_ingredients(new_ingredients_text)
    cleaned = " ".join(tokens)
    vec_tfidf = tfidf_vectorizer.transform([cleaned])
    vec_svd = svd.transform(vec_tfidf)
    vec_norm = normalizer.transform(vec_svd).astype(X_features.dtype)
    return int(kmeans_final.predict(vec_norm)[0])


# Contoh uji prediksi produk baru
sample_serum = "Water (Aqua), Niacinamide, Glycerin, Propanediol, Sodium Hyaluronate, Phenoxyethanol"
pred_c = predict_ingredient_cluster(sample_serum)
print(f"   Contoh prediksi untuk serum baru -> Masuk ke Cluster {pred_c}")

# ==============================================================================
# 10. EKSPOR DATA & MODEL UNTUK WEB DASHBOARD (VERCEL)
# ==============================================================================
import json

WEB_DATA_DIR = "data"
os.makedirs(WEB_DATA_DIR, exist_ok=True)

CLUSTER_LABELS = {
    0: "Hair Care (Conditioner & Mask)",
    1: "Makeup Emulsi/Maskara (Wax & Gum)",
    2: "Skincare Hidrasi & Serum (Hyaluronic)",
    3: "Parfum / Fine Fragrance",
    4: "Makeup Cair/Tahan Lama (Longwear Silicone)",
    5: "Minyak Botani & Butter",
    6: "Makeup Bibir/Stik Berbasis Wax",
    7: "Makeup Bedak/Eyeshadow (Mineral Powder)",
    8: "Skincare Gel/Moisturizer Berbasis Air",
    9: "Pembersih/Shampoo Berbasis Surfaktan",
}

for row in cluster_profiles:
    c_id = row["cluster"]
    row["label"] = CLUSTER_LABELS.get(c_id, f"Cluster {c_id}")

k_search_results = [
    {
        "k": int(k_val),
        "inertia": round(float(iner), 2),
        "silhouette": round(float(sil_val), 4),
        "davies_bouldin": round(float(db_val), 4),
    }
    for k_val, iner, sil_val, db_val in zip(k_range, inertias, silhouette_scores, db_scores)
]

summary_payload = {
    "total_raw": int(df_raw.shape[0]),
    "missing_ingredients": int(df_raw["ingredients"].isnull().sum()),
    "total_cleaned": int(df.shape[0]),
    "tfidf_features": int(X_tfidf.shape[1]),
    "svd_components": int(n_components),
    "explained_variance_pct": round(float(explained_var), 2),
    "best_k": int(best_k),
    "metrics": {
        "silhouette": round(float(final_sil), 4),
        "davies_bouldin": round(float(final_db), 4),
        "calinski_harabasz": round(float(final_ch), 2),
    },
    "k_search": k_search_results,
    "clusters": cluster_profiles,
}

with open(os.path.join(WEB_DATA_DIR, "summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary_payload, f, ensure_ascii=False)

# Ekspor produk dalam format ringkas untuk pencarian cepat di browser
products_payload = []
for _, r in df.iterrows():
    products_payload.append([
        str(r["product_id"]),
        str(r["product_name"]),
        str(r["brand_name"]) if pd.notna(r["brand_name"]) else "-",
        str(r["primary_category"]) if pd.notna(r["primary_category"]) else "-",
        round(float(r["price_usd"]), 2) if pd.notna(r["price_usd"]) else None,
        round(float(r["rating"]), 2) if pd.notna(r["rating"]) else None,
        int(r["ingredient_count"]),
        int(r["cluster"]),
    ])

with open(os.path.join(WEB_DATA_DIR, "products.json"), "w", encoding="utf-8") as f:
    json.dump(products_payload, f, ensure_ascii=False)

# Ekspor parameter model (TF-IDF + SVD + Centroids) agar predict_ingredient_cluster jalan di browser
model_bundle = {
    "vocab": {k: int(v) for k, v in tfidf_vectorizer.vocabulary_.items()},
    "idf": [round(float(x), 6) for x in tfidf_vectorizer.idf_],
    "svd_components": [[round(float(x), 5) for x in row] for row in svd.components_],
    "centroids": [[round(float(x), 6) for x in row] for row in kmeans_final.cluster_centers_],
    "cluster_labels": {str(k): v for k, v in CLUSTER_LABELS.items()},
}

with open(os.path.join(WEB_DATA_DIR, "model_bundle.json"), "w", encoding="utf-8") as f:
    json.dump(model_bundle, f, ensure_ascii=False)

print("10. Data web berhasil diekspor ke folder 'data/'!")
print("\nSelesai!")
