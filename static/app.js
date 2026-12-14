/* ShopSmart Frontend Controller */

const state = {
  activeTab: "dashboard",
  period: "6m",
  category: "All",
  country: "All",
  currency: "GBP",
  monthlyMetric: "revenue",
  charts: {},
  lastDashboardData: null,
};

const CATEGORY_ICONS = {
  "Home & Living": "🏠",
  "Fashion & Accessories": "👜",
  "Electronics & Clocks": "🎧",
  "Gifts & Others": "🎁",
};

const SEGMENT_COLORS = {
  Champions: "#16a34a",
  "Loyal Customers": "#1d4ed8",
  "Potential Loyalists": "#f59e0b",
  "At-Risk / Hibernating": "#dc2626",
};

const barValuePlugin = {
  id: "barValueLabels",
  afterDatasetsDraw(chart) {
    if (chart.canvas.id !== "monthlySalesChart") return;
    const { ctx } = chart;
    const meta = chart.getDatasetMeta(0);
    ctx.save();
    ctx.font = "700 11px Inter, sans-serif";
    ctx.fillStyle = "#1e293b";
    ctx.textAlign = "center";
    meta.data.forEach((bar, i) => {
      const val = chart.data.datasets[0].data[i];
      if (val == null) return;
      const label = val >= 1000 ? `${(val / 1000).toFixed(1)}k` : String(Math.round(val));
      ctx.fillText(label, bar.x, bar.y - 6);
    });
    ctx.restore();
  },
};
Chart.register(barValuePlugin);

function fmtNumber(val) {
  return Number(val || 0).toLocaleString();
}

function fmtCurrency(val, currencyCfg) {
  const sym = currencyCfg?.symbol || "£";
  const scale = currencyCfg?.scaleLabel ? ` ${currencyCfg.scaleLabel}` : "";
  return `${sym}${Number(val || 0).toLocaleString(undefined, { maximumFractionDigits: 1 })}${scale}`;
}

function renderGrowth(el, pct) {
  const num = Number(pct || 0);
  const isUp = num >= 0;
  el.className = `kpi-growth ${isUp ? "growth-up" : "growth-down"}`;
  el.textContent = `${isUp ? "↑" : "↓"} ${Math.abs(num)}% vs prior period`;
}

function destroyChart(key) {
  if (state.charts[key]) {
    state.charts[key].destroy();
    delete state.charts[key];
  }
}

function renderSparkline(canvasId, key, values, color) {
  destroyChart(key);
  const ctx = document.getElementById(canvasId).getContext("2d");
  state.charts[key] = new Chart(ctx, {
    type: "line",
    data: {
      labels: values.map((_, i) => i + 1),
      datasets: [
        {
          data: values,
          borderColor: color,
          backgroundColor: `${color}22`,
          fill: true,
          tension: 0.35,
          borderWidth: 2.2,
          pointRadius: 0,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false }, tooltip: { enabled: false } },
      scales: { x: { display: false }, y: { display: false } },
    },
  });
}

async function fetchJson(url, options) {
  const res = await fetch(url, options);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || "Request failed");
  }
  return res.json();
}

async function loadHealth() {
  const data = await fetchJson("/api/health");
  document.getElementById("sidebarDatasetMeta").textContent = `${fmtNumber(data.transactions)} real txns`;
  document.getElementById("sidebarDateRange").textContent = `${data.dateRange.min} → ${data.dateRange.max}`;

  const infoList = document.getElementById("settingsInfoList");
  infoList.innerHTML = `
    <li><strong>Dataset Source:</strong> ${data.datasetSource}</li>
    <li><strong>Cleaned Transactions:</strong> ${fmtNumber(data.transactions)}</li>
    <li><strong>Unique Customers:</strong> ${fmtNumber(data.customers)}</li>
    <li><strong>Unique Invoices / Orders:</strong> ${fmtNumber(data.orders)}</li>
    <li><strong>Date Span:</strong> ${data.dateRange.min} to ${data.dateRange.max}</li>
    <li><strong>ML Models Loaded:</strong> ${data.modelsLoaded ? "Yes (K-Means + Random Forest + Ridge)" : "No"}</li>
  `;
}

async function loadDashboard() {
  const params = new URLSearchParams({
    period: state.period,
    category: state.category,
    country: state.country,
    currency: state.currency,
  });
  const data = await fetchJson(`/api/dashboard?${params}`);
  state.lastDashboardData = data;

  // Sync filter dropdown options once
  populateSelect("categoryFilter", data.filters.categories, state.category);
  populateSelect("countryFilter", data.filters.countries, state.country);
  populateSelect("productCategorySelect", data.filters.categories, document.getElementById("productCategorySelect").value || "All");

  // KPIs
  document.getElementById("kpiCustomers").textContent = fmtNumber(data.kpis.totalCustomers);
  renderGrowth(document.getElementById("kpiCustomersGrowth"), data.kpis.customersGrowthPct);
  renderSparkline("sparkCustomers", "sparkCustomers", data.kpis.customerSparkline, "#1976d2");

  document.getElementById("kpiOrders").textContent = fmtNumber(data.kpis.totalOrders);
  renderGrowth(document.getElementById("kpiOrdersGrowth"), data.kpis.ordersGrowthPct);
  renderSparkline("sparkOrders", "sparkOrders", data.kpis.orderSparkline, "#188038");

  renderMonthlySalesChart(data);
  renderCategoryPie(data.categoryPreferences, data.currency);
  renderShoppingTrends(data.shoppingTrends);

  // Most Popular Category
  const pop = data.mostPopularCategory;
  document.getElementById("popularIconBox").textContent = CATEGORY_ICONS[pop.category] || "🛒";
  document.getElementById("popularCatName").textContent = pop.category;
  document.getElementById("popularCatShare").textContent = `${pop.sharePct}%`;
  const growthSign = pop.growthPct >= 0 ? "↑" : "↓";
  document.getElementById("popularCatGrowth").textContent = `${growthSign} ${Math.abs(pop.growthPct)}% compared to prior period`;
  document.getElementById("popularTopProduct").textContent = `Top item: ${pop.topProduct}`;

  // ML Highlight strip
  const ml = data.mlHighlight;
  document.getElementById("dashboardMlSummary").textContent =
    `Random Forest ROC-AUC: ${ml.classifierAuc} (${(ml.classifierAccuracy * 100).toFixed(1)}% acc)  •  Ridge Forecast R²: ${ml.forecastR2}  •  K-Means Silhouette: ${ml.silhouetteScore}`;
}

function populateSelect(id, options, currentVal) {
  const el = document.getElementById(id);
  const existing = Array.from(el.options).map((o) => o.value);
  if (existing.length === options.length && existing.every((v, i) => v === options[i])) return;
  el.innerHTML = options.map((opt) => `<option value="${opt}">${opt === "All" ? `All ${id.includes("country") ? "Countries" : "Categories"}` : opt}</option>`).join("");
  el.value = options.includes(currentVal) ? currentVal : "All";
}

function renderMonthlySalesChart(data) {
  destroyChart("monthlySales");
  const isOrders = state.monthlyMetric === "orders";
  const rows = isOrders ? data.monthlySales.filter((r) => !r.isForecast) : data.monthlySales;
  const ctx = document.getElementById("monthlySalesChart").getContext("2d");

  state.charts.monthlySales = new Chart(ctx, {
    type: "bar",
    data: {
      labels: rows.map((r) => r.label),
      datasets: [
        {
          label: isOrders ? "Orders" : `Revenue (${data.currency.unitLabel})`,
          data: rows.map((r) => (isOrders ? r.orders : r.revenue)),
          backgroundColor: rows.map((r) => (r.isForecast ? "#10b981" : "#1565c0")),
          borderRadius: 6,
          maxBarThickness: 44,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      layout: { padding: { top: 20 } },
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: (ctxItem) =>
              isOrders
                ? `Orders: ${fmtNumber(ctxItem.raw)}`
                : `Revenue: ${fmtCurrency(ctxItem.raw, data.currency)}`,
          },
        },
      },
      scales: {
        y: { beginAtZero: true, grid: { color: "#f1f5f9" } },
        x: { grid: { display: false } },
      },
    },
  });
}

function renderCategoryPie(categories, currencyCfg) {
  destroyChart("categoryPie");
  const ctx = document.getElementById("categoryPieChart").getContext("2d");
  const colors = ["#1976d2", "#22c55e", "#06b6d4", "#1e3a8a", "#f59e0b"];
  state.charts.categoryPie = new Chart(ctx, {
    type: "doughnut",
    data: {
      labels: categories.map((c) => `${c.category} (${c.sharePct}%)`),
      datasets: [
        {
          data: categories.map((c) => c.revenue),
          backgroundColor: colors.slice(0, categories.length),
          borderWidth: 2,
          borderColor: "#ffffff",
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      cutout: "48%",
      plugins: {
        legend: { position: "right", labels: { boxWidth: 12, font: { size: 12, weight: "600" } } },
        tooltip: {
          callbacks: {
            label: (item) => `${item.label}: ${fmtCurrency(item.raw, currencyCfg)}`,
          },
        },
      },
    },
  });
}

function renderShoppingTrends(trends) {
  destroyChart("shoppingTrends");
  const ctx = document.getElementById("shoppingTrendsChart").getContext("2d");
  state.charts.shoppingTrends = new Chart(ctx, {
    type: "line",
    data: {
      labels: trends.map((t) => t.label),
      datasets: [
        {
          label: "Repeat Customers (%)",
          data: trends.map((t) => t.repeatPct),
          borderColor: "#1565c0",
          backgroundColor: "rgba(21,101,192,0.1)",
          tension: 0.3,
          borderWidth: 2.5,
          pointRadius: 4,
        },
        {
          label: "New Customers (%)",
          data: trends.map((t) => t.newPct),
          borderColor: "#188038",
          backgroundColor: "rgba(24,128,56,0.1)",
          tension: 0.3,
          borderWidth: 2.5,
          pointRadius: 4,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { position: "bottom" },
      },
      scales: {
        y: {
          min: 0,
          max: 100,
          ticks: { callback: (v) => `${v}%` },
          grid: { color: "#f1f5f9" },
        },
        x: { grid: { display: false } },
      },
    },
  });
}

async function loadSalesTab() {
  const [salesData, dashData] = await Promise.all([
    fetchJson(`/api/sales?currency=${state.currency}`),
    state.lastDashboardData ? Promise.resolve(state.lastDashboardData) : fetchJson(`/api/dashboard?currency=${state.currency}`),
  ]);

  document.getElementById("salesTotalRev").textContent = fmtCurrency(dashData.kpis.totalRevenue, salesData.currency);
  document.getElementById("salesAov").textContent = fmtCurrency(dashData.kpis.avgOrderValue, salesData.currency);
  document.getElementById("salesForecastR2").textContent = salesData.forecastMetrics.r2 ?? "—";
  document.getElementById("salesForecastMae").textContent = `£${fmtNumber(salesData.forecastMetrics.mae)}`;

  destroyChart("countrySales");
  state.charts.countrySales = new Chart(document.getElementById("countrySalesChart").getContext("2d"), {
    type: "bar",
    data: {
      labels: salesData.byCountry.map((c) => c.country),
      datasets: [
        {
          label: `Revenue (${salesData.currency.unitLabel})`,
          data: salesData.byCountry.map((c) => c.revenue),
          backgroundColor: "#1976d2",
          borderRadius: 5,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
    },
  });

  destroyChart("weekdaySales");
  state.charts.weekdaySales = new Chart(document.getElementById("weekdaySalesChart").getContext("2d"), {
    type: "bar",
    data: {
      labels: salesData.byWeekday.map((w) => w.weekday),
      datasets: [
        {
          label: `Revenue (${salesData.currency.unitLabel})`,
          data: salesData.byWeekday.map((w) => w.revenue),
          backgroundColor: "#188038",
          borderRadius: 5,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
    },
  });

  document.getElementById("forecastTableBody").innerHTML = salesData.forecasts
    .map(
      (fc) => `
      <tr>
        <td><strong>${fc.label}</strong></td>
        <td><strong>${fmtCurrency(fc.predictedRevenue, salesData.currency)}</strong></td>
        <td>${fmtCurrency(fc.lowerBound, salesData.currency)}</td>
        <td>${fmtCurrency(fc.upperBound, salesData.currency)}</td>
      </tr>`
    )
    .join("");
}

async function loadCustomersTab() {
  const segment = document.getElementById("segmentFilterSelect").value;
  const search = document.getElementById("customerSearchInput").value;
  const params = new URLSearchParams({ segment, search, limit: "40" });
  const data = await fetchJson(`/api/customers?${params}`);

  const m = data.classifierMetrics;
  document.getElementById("mlAuc").textContent = m.rocAuc;
  document.getElementById("mlAccuracy").textContent = `${(m.accuracy * 100).toFixed(1)}%`;
  document.getElementById("mlF1").textContent = m.f1;
  document.getElementById("mlSilhouette").textContent = data.silhouetteScore;

  // Segment Profile Cards
  document.getElementById("segmentProfilesGrid").innerHTML = data.profiles
    .map(
      (p) => `
      <div class="segment-card">
        <div class="segment-name">${p.segment}</div>
        <div class="segment-count">${fmtNumber(p.count)} customers (${p.sharePct}%)</div>
        <div class="segment-stats">
          <span>Avg Recency: <strong>${p.avgRecency}d</strong></span>
          <span>Avg Orders: <strong>${p.avgFrequency}</strong></span>
          <span>Avg Spend: <strong>£${fmtNumber(p.avgMonetary)}</strong></span>
        </div>
      </div>`
    )
    .join("");

  // RFM Scatter Plot
  destroyChart("rfmScatter");
  const grouped = {};
  data.scatter.forEach((pt) => {
    if (!grouped[pt.segment]) grouped[pt.segment] = [];
    grouped[pt.segment].push({ x: pt.recency, y: Math.min(pt.monetary, 15000) });
  });
  state.charts.rfmScatter = new Chart(document.getElementById("rfmScatterChart").getContext("2d"), {
    type: "scatter",
    data: {
      datasets: Object.entries(grouped).map(([seg, pts]) => ({
        label: seg,
        data: pts,
        backgroundColor: SEGMENT_COLORS[seg] || "#64748b",
        pointRadius: 4,
      })),
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { title: { display: true, text: "Recency (Days)" } },
        y: { title: { display: true, text: "Monetary Spend (£, capped at 15k)" } },
      },
    },
  });

  // Feature Importance Chart in Settings
  destroyChart("featureImportance");
  state.charts.featureImportance = new Chart(document.getElementById("featureImportanceChart").getContext("2d"), {
    type: "bar",
    data: {
      labels: m.featureImportances.map((f) => f.feature),
      datasets: [
        {
          label: "Importance",
          data: m.featureImportances.map((f) => (f.importance * 100).toFixed(1)),
          backgroundColor: "#1565c0",
          borderRadius: 5,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { x: { ticks: { callback: (v) => `${v}%` } } },
    },
  });

  // Table rows
  const tbody = document.getElementById("customersTableBody");
  tbody.innerHTML = data.customers
    .map(
      (c) => `
      <tr data-recency="${c.recency}" data-frequency="${c.frequency}" data-monetary="${c.monetary}" data-products="${c.distinctProducts}">
        <td><strong>${c.customerId}</strong></td>
        <td>${c.country}</td>
        <td>${c.favoriteCategory}</td>
        <td>${c.recency}</td>
        <td>${c.frequency}</td>
        <td>£${fmtNumber(c.monetary)}</td>
        <td><span class="seg-pill">${c.segment}</span></td>
        <td><strong>${c.repeatProbability}%</strong></td>
        <td><span class="risk-pill risk-${c.churnRisk.toLowerCase()}">${c.churnRisk}</span></td>
      </tr>`
    )
    .join("");

  tbody.querySelectorAll("tr").forEach((tr) => {
    tr.addEventListener("click", () => {
      document.getElementById("predRecency").value = tr.dataset.recency;
      document.getElementById("predFrequency").value = tr.dataset.frequency;
      document.getElementById("predMonetary").value = tr.dataset.monetary;
      document.getElementById("predProducts").value = tr.dataset.products;
      runPrediction();
      window.scrollTo({ top: 0, behavior: "smooth" });
    });
  });
}

async function runPrediction() {
  const payload = {
    recency: Number(document.getElementById("predRecency").value),
    frequency: Number(document.getElementById("predFrequency").value),
    monetary: Number(document.getElementById("predMonetary").value),
    distinct_products: Number(document.getElementById("predProducts").value),
  };
  const res = await fetchJson("/api/predict/customer", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

  document.getElementById("predProbVal").textContent = `${res.repeatProbability}%`;
  document.getElementById("predProbBar").style.width = `${res.repeatProbability}%`;
  document.getElementById("predSegmentPill").textContent = res.segment;

  const riskEl = document.getElementById("predRiskPill");
  riskEl.textContent = `${res.churnRisk} Churn Risk`;
  riskEl.className = `risk-pill risk-${res.churnRisk.toLowerCase()}`;
  document.getElementById("predActionText").textContent = `${res.segmentDescription} Action: ${res.recommendedAction}`;
}

async function loadProductsTab() {
  const category = document.getElementById("productCategorySelect").value;
  const search = document.getElementById("productSearchInput").value;
  const params = new URLSearchParams({ category, search, currency: state.currency, limit: "50" });
  const data = await fetchJson(`/api/products?${params}`);

  document.getElementById("productsTableBody").innerHTML = data.products
    .map(
      (p) => `
      <tr>
        <td><code>${p.stockCode}</code></td>
        <td>${p.description}</td>
        <td>${p.category}</td>
        <td>${fmtNumber(p.unitsSold)}</td>
        <td>${fmtNumber(p.orders)}</td>
        <td>${fmtCurrency(p.avgPrice, data.currency)}</td>
        <td><strong>${fmtCurrency(p.revenue, data.currency)}</strong></td>
      </tr>`
    )
    .join("");
}

function switchTab(tabName) {
  state.activeTab = tabName;
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.tab === tabName);
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `tab-${tabName}`);
  });

  if (tabName === "sales") loadSalesTab();
  if (tabName === "customers" || tabName === "settings") loadCustomersTab();
  if (tabName === "products") loadProductsTab();
}

function bindEvents() {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  document.getElementById("jumpToMlBtn").addEventListener("click", () => switchTab("customers"));

  ["periodFilter", "categoryFilter", "countryFilter", "currencyFilter"].forEach((id) => {
    document.getElementById(id).addEventListener("change", async (e) => {
      if (id === "periodFilter") state.period = e.target.value;
      if (id === "categoryFilter") state.category = e.target.value;
      if (id === "countryFilter") state.country = e.target.value;
      if (id === "currencyFilter") state.currency = e.target.value;
      await loadDashboard();
      if (state.activeTab === "sales") loadSalesTab();
      if (state.activeTab === "products") loadProductsTab();
    });
  });

  document.getElementById("monthlyMetricSelect").addEventListener("change", (e) => {
    state.monthlyMetric = e.target.value;
    if (state.lastDashboardData) renderMonthlySalesChart(state.lastDashboardData);
  });

  document.getElementById("predictForm").addEventListener("submit", (e) => {
    e.preventDefault();
    runPrediction();
  });

  document.getElementById("segmentFilterSelect").addEventListener("change", loadCustomersTab);
  document.getElementById("customerSearchInput").addEventListener("input", loadCustomersTab);
  document.getElementById("productCategorySelect").addEventListener("change", loadProductsTab);
  document.getElementById("productSearchInput").addEventListener("input", loadProductsTab);

  document.getElementById("uploadForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fileInput = document.getElementById("csvFileInput");
    const msg = document.getElementById("uploadStatusMsg");
    if (!fileInput.files.length) return;

    const formData = new FormData();
    formData.append("file", fileInput.files[0]);
    msg.textContent = "Uploading dataset and retraining ML models...";
    try {
      const res = await fetchJson("/api/data/upload", { method: "POST", body: formData });
      msg.textContent = `✅ ${res.message} (${fmtNumber(res.transactions)} txns, ${fmtNumber(res.customers)} customers)`;
      await Promise.all([loadHealth(), loadDashboard(), loadCustomersTab()]);
    } catch (err) {
      msg.textContent = `❌ ${err.message}`;
    }
  });

  document.getElementById("resetDatasetBtn").addEventListener("click", async () => {
    const msg = document.getElementById("uploadStatusMsg");
    msg.textContent = "Restoring UCI Online Retail dataset and retraining models...";
    try {
      const res = await fetchJson("/api/data/reset", { method: "POST" });
      msg.textContent = `✅ ${res.message}`;
      await Promise.all([loadHealth(), loadDashboard(), loadCustomersTab()]);
    } catch (err) {
      msg.textContent = `❌ ${err.message}`;
    }
  });
}

(async function init() {
  bindEvents();
  await loadHealth();
  await loadDashboard();
  await runPrediction();
})();
