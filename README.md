# Pemodelan Clustering Ingredients Kosmetik (K-Means & TF-IDF)

Proyek Sains Data — Program Studi Sains Data, Institut Teknologi Sumatera (2026).

## Ringkasan Model
- **Dataset:** Sephora Products and Skincare Reviews (`product_info.csv` → 7.465 produk valid)
- **Preprocessing:** Parsing daftar INCI, penghapusan noise, tokenisasi bahan utuh (`sodium_hyaluronate`)
- **Ekstraksi Fitur:** `TfidfVectorizer` (`min_df=5`, `max_df=0.85`, `sublinear_tf=True`) → 3.317 fitur
- **Reduksi Dimensi:** `TruncatedSVD` (30 komponen) + Normalisasi L2
- **Clustering:** `KMeans(n_clusters=10, init="k-means++", n_init=20, max_iter=500, random_state=42)`
- **Evaluasi:** Silhouette Score `0.1329`, Davies-Bouldin Index `2.2774`, Calinski-Harabasz `456.82`

## Struktur File
- `clustering_ingredients_kmeans.py` — Script pipeline lengkap + ekspor data web ke `data/`
- `index.html`, `styles.css`, `app.js` — Dashboard web interaktif & fitur prediksi cluster (`predict_ingredient_cluster`)
- `data/` — Data JSON ringkas & bobot model untuk dashboard web
- `outputs/` — Grafik hasil evaluasi & file CSV (`cluster_profiles.csv`, `product_clustered.csv`)
- `vercel.json` — Konfigurasi deployment statis ke Vercel

## Cara Deploy ke Vercel (Gratis)
1. Upload seluruh isi folder ini ke repository **GitHub**.
2. Buka [vercel.com](https://vercel.com), login menggunakan akun GitHub.
3. Klik **Add New Project** → pilih repository GitHub ini → klik **Deploy**.
4. Website langsung aktif di domain `https://<nama-project>.vercel.app`.
