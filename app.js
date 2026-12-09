const state = {
  summary: null,
  products: [],
  filtered: [],
  model: null,
  page: 1,
  pageSize: 25,
};

const PRESETS = {
  serum: "Water (Aqua), Niacinamide, Glycerin, Propanediol, Sodium Hyaluronate, Panthenol, Phenoxyethanol",
  parfum: "Alcohol Denat., Parfum (Fragrance), Aqua (Water), Limonene, Linalool, Citronellol, Geraniol, Coumarin",
  lipstik: "Octyldodecanol, Polybutene, Polyethylene, Synthetic Wax, Diisostearyl Malate, Mica, Tocopherol",
  shampoo: "Water (Aqua), Sodium Cocoyl Isethionate, Cocamidopropyl Betaine, Glycerin, Sodium Chloride, Citric Acid, Sodium Benzoate",
  bedak: "Talc, Mica, Silica, Zinc Stearate, Dimethicone, Boron Nitride, Caprylyl Glycol",
};

// Tab navigation
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});

function switchTab(tabId) {
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabId));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabId}`));
}

// Load all JSON data
async function init() {
  try {
    const [summaryRes, productsRes] = await Promise.all([
      fetch("data/summary.json"),
      fetch("data/products.json"),
    ]);
    state.summary = await summaryRes.json();
    state.products = await productsRes.json();
    state.filtered = state.products;

    renderOverview();
    renderClusters();
    populateFilters();
    renderProducts();
  } catch (err) {
    console.error("Gagal memuat data:", err);
    document.getElementById("clusters-grid").innerHTML =
      `<p class="loading-text">Gagal memuat data JSON. Pastikan membuka lewat server/Vercel (bukan file://).</p>`;
  }
}

function renderOverview() {
  const s = state.summary;
  document.getElementById("kpi-products").textContent = s.total_cleaned.toLocaleString("id-ID");
  document.getElementById("kpi-features").textContent = s.tfidf_features.toLocaleString("id-ID");
  document.getElementById("kpi-k").textContent = `k = ${s.best_k}`;
  document.getElementById("kpi-sil").textContent = s.metrics.silhouette.toFixed(4).replace(".", ",");
  document.getElementById("kpi-dbi").textContent = s.metrics.davies_bouldin.toFixed(4).replace(".", ",");
  document.getElementById("kpi-ch").textContent = s.metrics.calinski_harabasz.toFixed(2).replace(".", ",");

  document.getElementById("tbl-sil").innerHTML = `<strong>${s.metrics.silhouette.toFixed(4).replace(".", ",")}</strong>`;
  document.getElementById("tbl-dbi").innerHTML = `<strong>${s.metrics.davies_bouldin.toFixed(4).replace(".", ",")}</strong>`;
  document.getElementById("tbl-ch").innerHTML = `<strong>${s.metrics.calinski_harabasz.toFixed(2).replace(".", ",")}</strong>`;
}

function renderClusters() {
  const grid = document.getElementById("clusters-grid");
  grid.innerHTML = "";

  state.summary.clusters.forEach((c) => {
    const pills = c.top_ingredients
      .split(",")
      .slice(0, 8)
      .map((item) => `<span class="ing-pill">${item.trim()}</span>`)
      .join("");

    const card = document.createElement("div");
    card.className = "cluster-card";
    card.innerHTML = `
      <div class="cluster-top">
        <div>
          <span class="cluster-id-badge">Cluster ${c.cluster}</span>
          <h3 class="cluster-title">${c.label}</h3>
        </div>
      </div>
      <div class="cluster-stats">
        <div><span>Produk</span><strong>${c.jumlah_produk.toLocaleString("id-ID")}</strong></div>
        <div><span>Rata² Harga</span><strong>$${c.rata2_harga_usd.toFixed(2)}</strong></div>
        <div><span>Rating</span><strong>★ ${c.rata2_rating.toFixed(2)}</strong></div>
      </div>
      <div>
        <div class="kpi-label" style="margin-bottom:6px">Top Ingredients</div>
        <div class="ing-pills">${pills}</div>
      </div>
      <div class="cluster-footer">
        <span class="kpi-sub">${c.top_kategori.replace(/[{}']/g, "")}</span>
        <button class="btn-link" data-cluster="${c.cluster}">Lihat Produk</button>
      </div>
    `;
    card.querySelector(".btn-link").addEventListener("click", () => {
      document.getElementById("filter-cluster").value = String(c.cluster);
      applyFilters();
      switchTab("products");
    });
    grid.appendChild(card);
  });
}

function populateFilters() {
  const clusterSelect = document.getElementById("filter-cluster");
  state.summary.clusters.forEach((c) => {
    const opt = document.createElement("option");
    opt.value = String(c.cluster);
    opt.textContent = `Cluster ${c.cluster} — ${c.label}`;
    clusterSelect.appendChild(opt);
  });

  const categories = [...new Set(state.products.map((p) => p[3]).filter((v) => v && v !== "-"))].sort();
  const catSelect = document.getElementById("filter-category");
  categories.forEach((cat) => {
    const opt = document.createElement("option");
    opt.value = cat;
    opt.textContent = cat;
    catSelect.appendChild(opt);
  });

  document.getElementById("search-input").addEventListener("input", applyFilters);
  clusterSelect.addEventListener("change", applyFilters);
  catSelect.addEventListener("change", applyFilters);
}

function applyFilters() {
  const q = document.getElementById("search-input").value.trim().toLowerCase();
  const cl = document.getElementById("filter-cluster").value;
  const cat = document.getElementById("filter-category").value;

  state.filtered = state.products.filter((p) => {
    if (cl !== "all" && String(p[7]) !== cl) return false;
    if (cat !== "all" && p[3] !== cat) return false;
    if (q && !p[1].toLowerCase().includes(q) && !p[2].toLowerCase().includes(q)) return false;
    return true;
  });
  state.page = 1;
  renderProducts();
}

function renderProducts() {
  const total = state.filtered.length;
  const totalPages = Math.max(1, Math.ceil(total / state.pageSize));
  state.page = Math.min(state.page, totalPages);

  const start = (state.page - 1) * state.pageSize;
  const slice = state.filtered.slice(start, start + state.pageSize);

  document.getElementById("products-count").textContent =
    `Menampilkan ${slice.length} dari ${total.toLocaleString("id-ID")} produk`;

  const tbody = document.getElementById("products-tbody");
  tbody.innerHTML = slice
    .map(
      (p) => `
      <tr>
        <td><code>${p[0]}</code></td>
        <td><strong>${escapeHtml(p[1])}</strong></td>
        <td>${escapeHtml(p[2])}</td>
        <td>${escapeHtml(p[3])}</td>
        <td>${p[4] !== null ? "$" + p[4].toFixed(2) : "—"}</td>
        <td>${p[5] !== null ? p[5].toFixed(2) : "—"}</td>
        <td>${p[6]}</td>
        <td><span class="cluster-id-badge">Cluster ${p[7]}</span></td>
      </tr>`
    )
    .join("");

  const pag = document.getElementById("pagination");
  pag.innerHTML = `
    <button class="page-btn" ${state.page <= 1 ? "disabled" : ""} id="prev-page">Sebelumnya</button>
    <span>Hal ${state.page} / ${totalPages}</span>
    <button class="page-btn" ${state.page >= totalPages ? "disabled" : ""} id="next-page">Berikutnya</button>
  `;
  pag.querySelector("#prev-page").addEventListener("click", () => {
    state.page--;
    renderProducts();
  });
  pag.querySelector("#next-page").addEventListener("click", () => {
    state.page++;
    renderProducts();
  });
}

// Prediction pipeline in JS (matches Python TF-IDF -> SVD -> L2 Norm -> KMeans)
const NOISE_REGEXES = [
  /\bmay contain\b.*/g,
  /\bpeut contenir\b.*/g,
  /\bactive ingredients?\b:?/g,
  /\binactive ingredients?\b:?/g,
  /\bother ingredients?\b:?/g,
  /\bingredients?\b:?/g,
  /\(\+\/-\)/g,
  /\*+/g,
];

function cleanInciToTokens(rawText) {
  let text = rawText.toLowerCase();
  text = text.replace(/\([^)]*\)/g, "").replace(/\[[^\]]*\]/g, "");
  for (const rx of NOISE_REGEXES) {
    text = text.replace(rx, " ");
  }
  const tokens = [];
  for (const part of text.split(/[,;]+/)) {
    let item = part.replace(/[^a-z0-9\s\-/]/g, " ");
    item = item.replace(/\s+/g, " ").replace(/^[ \-/.]+|[ \-/.]+$/g, "");
    if (item.length < 2 || item.length > 60 || /^\d+$/.test(item)) continue;
    if (item.includes("eau de parfum") && item.split(" ").length <= 5) continue;
    tokens.push(item.replace(/ /g, "_"));
  }
  return tokens;
}

async function ensureModelLoaded() {
  if (state.model) return state.model;
  const res = await fetch("data/model_bundle.json");
  state.model = await res.json();
  return state.model;
}

async function predictCluster(inciText) {
  const model = await ensureModelLoaded();
  const tokens = cleanInciToTokens(inciText);
  if (tokens.length === 0) return null;

  // Count term frequency for known vocabulary
  const counts = new Map();
  for (const tok of tokens) {
    const idx = model.vocab[tok];
    if (idx !== undefined) {
      counts.set(idx, (counts.get(idx) || 0) + 1);
    }
  }
  if (counts.size === 0) return { error: "Tidak ada bahan yang cocok dengan kosakata model (3.317 fitur)." };

  // sublinear_tf = 1 + log(tf), multiplied by idf, then L2 normalized (sklearn TfidfVectorizer default)
  const tfidfEntries = [];
  let tfidfNormSq = 0;
  for (const [idx, tf] of counts.entries()) {
    const val = (1 + Math.log(tf)) * model.idf[idx];
    tfidfEntries.push([idx, val]);
    tfidfNormSq += val * val;
  }
  const tfidfNorm = Math.sqrt(tfidfNormSq) || 1;
  for (const entry of tfidfEntries) {
    entry[1] /= tfidfNorm;
  }

  // TruncatedSVD transform (30 components)
  const nComp = model.svd_components.length;
  const svdVec = new Array(nComp).fill(0);
  for (let c = 0; c < nComp; c++) {
    const compRow = model.svd_components[c];
    let sum = 0;
    for (const [idx, val] of tfidfEntries) {
      sum += val * compRow[idx];
    }
    svdVec[c] = sum;
  }

  // L2 Normalize after SVD
  let svdNormSq = 0;
  for (let c = 0; c < nComp; c++) svdNormSq += svdVec[c] * svdVec[c];
  const svdNorm = Math.sqrt(svdNormSq) || 1;
  for (let c = 0; c < nComp; c++) svdVec[c] /= svdNorm;

  // Distance to each K-Means centroid
  const distances = model.centroids.map((centroid, clusterId) => {
    let distSq = 0;
    for (let c = 0; c < nComp; c++) {
      const diff = svdVec[c] - centroid[c];
      distSq += diff * diff;
    }
    return { cluster: clusterId, distance: Math.sqrt(distSq), label: model.cluster_labels[String(clusterId)] };
  });

  distances.sort((a, b) => a.distance - b.distance);
  return {
    best: distances[0],
    top3: distances.slice(0, 3),
    matchedCount: counts.size,
    totalTokens: tokens.length,
  };
}

document.querySelectorAll(".preset-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.getElementById("inci-input").value = PRESETS[btn.dataset.preset] || "";
  });
});

document.getElementById("clear-btn").addEventListener("click", () => {
  document.getElementById("inci-input").value = "";
  document.getElementById("predict-result").innerHTML =
    `<div class="predict-empty">Masukkan komposisi bahan di sebelah kiri lalu klik <strong>Prediksi Cluster</strong>.</div>`;
});

document.getElementById("predict-btn").addEventListener("click", async () => {
  const input = document.getElementById("inci-input").value.trim();
  const resultEl = document.getElementById("predict-result");
  if (!input) {
    resultEl.innerHTML = `<p class="muted">Silakan masukkan daftar ingredients terlebih dahulu.</p>`;
    return;
  }

  resultEl.innerHTML = `<p class="muted">Memproses model TF-IDF &amp; SVD...</p>`;
  const res = await predictCluster(input);

  if (!res) {
    resultEl.innerHTML = `<p class="muted">Format ingredients tidak terbaca. Pisahkan bahan dengan tanda koma.</p>`;
    return;
  }
  if (res.error) {
    resultEl.innerHTML = `<p class="muted">${res.error}</p>`;
    return;
  }

  const similar = state.products.filter((p) => p[7] === res.best.cluster).slice(0, 5);
  const similarHtml = similar
    .map((p) => `<li><strong>${escapeHtml(p[1])}</strong> — ${escapeHtml(p[2])} (${escapeHtml(p[3])})</li>`)
    .join("");

  const top3Html = res.top3
    .map((d) => `<li>Cluster ${d.cluster}: ${d.label} (jarak: ${d.distance.toFixed(4)})</li>`)
    .join("");

  resultEl.innerHTML = `
    <div class="predict-box">
      <span class="cluster-id-badge">Cluster ${res.best.cluster}</span>
      <h4>${res.best.label}</h4>
      <p class="kpi-sub" style="margin:0">${res.matchedCount} dari ${res.totalTokens} token bahan dikenali model</p>
    </div>
    <div>
      <strong style="font-size:0.85rem">3 Kandidat Cluster Terdekat:</strong>
      <ul class="similar-list">${top3Html}</ul>
    </div>
    <div style="margin-top:14px">
      <strong style="font-size:0.85rem">Contoh Produk Serupa di Cluster ${res.best.cluster}:</strong>
      <ul class="similar-list">${similarHtml}</ul>
    </div>
  `;
});

function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, (m) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[m]));
}

init();
