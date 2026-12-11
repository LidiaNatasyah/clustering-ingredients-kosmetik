# KLASTERISASI EKSTRAKSI INGREDIENTS KOSMTEIK MENGGUNAKAN PENDEKATAN K-MEANS

Proyek Sains Data — Program Studi Sains Data, Institut Teknologi Sumatera (2026).

**Website Demo:** https://clustering-ingredients-kosmetik.vercel.app/

## Tim Penyusun
- **Iqfina Haula Halika** (123450076)
- **Lidia Natasyah Marpaung** (123450015)
- **Feby Wulandari** (123450042)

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
