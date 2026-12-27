/* =====================================================================
   EduGuard AI — Interactive Frontend Controller
   ===================================================================== */

(() => {
  "use strict";

  const APP = {
    overview: null,
    page: "home",
    mode: "full",        // 'full' | 'early'
    model: "lr",         // 'lr' | 'gb'
    cmModel: "Logistic Regression",
    sortKey: "roc_auc",
    sortDir: "desc",
    batchRows: [],
    batchFilter: "all",
    predictTimer: null,
    lastProbPct: 0,
  };

  const ROC_COLORS = [
    "#0d9488", // Logistic Regression
    "#0f2942", // Gradient Boosting
    "#0284c7", // MLP
    "#d97706", // Extra Trees
    "#7c3aed", // Random Forest
    "#e11d48", // Decision Tree
    "#64748b", // Naive Bayes
    "#f59e0b", // KNN
  ];

  const SLIDER_FORMATS = {
    age_at_enrollment: (v) => `${Math.round(v)}`,
    high_school_gpa: (v) => Number(v).toFixed(2),
    final_gpa: (v) => Number(v).toFixed(2),
    admission_score: (v) => `${Math.round(v)}`,
    attendance_pct: (v) => `${Number(v).toFixed(1)}%`,
    study_hours_week: (v) => Number(v).toFixed(1),
    lms_logins_week: (v) => Number(v).toFixed(1),
    ai_tool_hours_week: (v) => Number(v).toFixed(1),
    part_time_job_hours: (v) => `${Math.round(v)}`,
    stress_index: (v) => Number(v).toFixed(1),
    commute_km: (v) => Number(v).toFixed(1),
    financial_aid_usd_k: (v) => `$${Number(v).toFixed(1)}k`,
  };

  // ---------------- HELPERS ----------------
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  function toast(msg, type = "info") {
    const wrap = $("#toastContainer");
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = msg;
    wrap.appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      el.style.transform = "translateY(10px)";
      el.style.transition = "all 0.25s ease";
      setTimeout(() => el.remove(), 260);
    }, 3200);
  }

  function animateNumber(el, target, { decimals = 0, suffix = "", prefix = "", duration = 650 } = {}) {
    if (!el) return;
    const startVal = parseFloat(el.dataset.numVal || "0") || 0;
    const endVal = Number(target) || 0;
    el.dataset.numVal = String(endVal);
    const start = performance.now();

    function frame(now) {
      const t = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - t, 3);
      const val = startVal + (endVal - startVal) * eased;
      el.textContent =
        prefix +
        (decimals > 0 ? val.toFixed(decimals) : Math.round(val).toLocaleString()) +
        suffix;
      if (t < 1) requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // ---------------- NAVIGATION ----------------
  function moveNavIndicator() {
    const indicator = $("#navIndicator");
    const active = $(".nav-link.active");
    if (!indicator || !active || window.innerWidth <= 780) return;
    indicator.style.width = `${active.offsetWidth}px`;
    indicator.style.transform = `translateX(${active.offsetLeft - 4}px)`;
  }

  function navigateTo(pageName) {
    const valid = ["home", "predict", "batch", "insights", "retrain"];
    if (!valid.includes(pageName)) pageName = "home";
    APP.page = pageName;

    $$(".page").forEach((p) => p.classList.remove("active"));
    const target = $(`#page-${pageName}`);
    if (target) {
      // Force reflow so animation replays cleanly
      void target.offsetWidth;
      target.classList.add("active");
    }

    $$(".nav-link").forEach((btn) => btn.classList.toggle("active", btn.dataset.nav === pageName));
    $(".nav-links")?.classList.remove("open");
    moveNavIndicator();

    if (history.replaceState) {
      history.replaceState(null, "", `#${pageName}`);
    }
    window.scrollTo({ top: 0, behavior: "smooth" });

    // Re-trigger dynamic SVG animations on page view
    if (pageName === "insights") {
      renderInsights();
    } else if (pageName === "home") {
      renderOverview();
    } else if (pageName === "predict") {
      runPrediction();
    }
  }

  // ---------------- MODE SWITCHER ----------------
  function setMode(mode) {
    if (mode !== "full" && mode !== "early") return;
    APP.mode = mode;

    $$(".mode-seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
    $("#modeBarText").innerHTML =
      mode === "full"
        ? `Mode: <strong>Full Model</strong> (includes Final GPA — highest accuracy)`
        : `Mode: <strong>Early-Warning</strong> (excludes Final GPA — zero leakage early prediction)`;

    const gpaWrap = $("#finalGpaWrap");
    if (gpaWrap) gpaWrap.classList.toggle("disabled-mode", mode === "early");
    const gpaInp = $("#inp_final_gpa");
    if (gpaInp) gpaInp.disabled = mode === "early";

    // Reset default threshold for LR in this mode
    if (APP.overview) {
      const m = APP.overview.metrics.modes[mode];
      const thresh = APP.model === "lr" ? m.best_lr_threshold : 0.50;
      $("#thresholdSlider").value = thresh;
      $("#batchThresholdInput").value = thresh;
      updateThresholdTick(thresh);
    }

    renderOverview();
    renderInsights();
    if (APP.page === "predict") runPrediction();
  }

  // ---------------- LOAD DATA ----------------
  async function loadOverview() {
    try {
      const res = await fetch("/api/overview");
      if (!res.ok) throw new Error("Failed to load overview");
      APP.overview = await res.json();
      populateFormOptions();
      updateSourcePill();
      renderOverview();
      renderInsights();
      renderActiveMeta();
      // Apply first persona defaults on initial load
      const m = APP.overview.metrics.modes[APP.mode];
      $("#thresholdSlider").value = m.best_lr_threshold;
      $("#batchThresholdInput").value = m.best_lr_threshold;
      updateThresholdTick(m.best_lr_threshold);
      applyPreset("moderate", false);
    } catch (err) {
      toast("Could not connect to EduGuard backend.", "error");
      console.error(err);
    }
  }

  function updateSourcePill() {
    const src = APP.overview.metrics.data_source;
    const pill = $("#sourcePill");
    const txt = $("#sourcePillText");
    if (src === "demo") {
      pill.classList.add("demo");
      txt.textContent = "Calibrated Demo Data";
    } else if (src === "uploaded") {
      pill.classList.remove("demo");
      txt.textContent = "Your Uploaded CSV";
    } else {
      pill.classList.remove("demo");
      txt.textContent = "Local students.csv";
    }
  }

  // ---------------- OVERVIEW PAGE ----------------
  function renderOverview() {
    if (!APP.overview) return;
    const metrics = APP.overview.metrics;
    const modeData = metrics.modes[APP.mode];
    const lrRow = modeData.leaderboard.find((r) => r.model === "Logistic Regression");
    const gbRow = modeData.leaderboard.find((r) => r.model === "Gradient Boosting");
    const bestRow = modeData.leaderboard[0];

    animateNumber($("#kpiTotalStudents"), metrics.total_rows, { decimals: 0 });
    $("#kpiDropoutRate").textContent = `${(metrics.dropout_rate * 100).toFixed(1)}% dropout rate (${metrics.dropout_count.toLocaleString()})`;

    animateNumber($("#kpiBestAuc"), bestRow.roc_auc * 100, { decimals: 1, suffix: "%" });
    $("#kpiBestAucModel").textContent = `${bestRow.model} (${APP.mode === "full" ? "Full" : "Early"})`;

    animateNumber($("#kpiLrRecall"), lrRow.recall * 100, { decimals: 1, suffix: "%" });
    const heroRecall = $("#heroRecallValue");
    if (heroRecall) heroRecall.textContent = `${(lrRow.recall * 100).toFixed(1)}%`;
    animateNumber($("#kpiGbF1"), gbRow.f1 * 100, { decimals: 1, suffix: "%" });

    // Program bars
    const progWrap = $("#programBars");
    const programs = APP.overview.stats.program_breakdown || [];
    const maxRate = Math.max(...programs.map((p) => p.dropout_rate), 1);
    progWrap.innerHTML = programs
      .map(
        (p) => `
        <div class="bar-row">
          <div class="bar-meta">
            <span>${escapeHtml(p.program)}</span>
            <span>${p.dropout_rate.toFixed(1)}% (${p.students.toLocaleString()})</span>
          </div>
          <div class="bar-track">
            <div class="bar-fill navy" data-width="${(p.dropout_rate / maxRate) * 100}%"></div>
          </div>
        </div>`
      )
      .join("");

    // Top factors preview
    const topCoefs = modeData.lr_coefficients
      .filter((c) => !c.raw_feature.startsWith("cat__gender_"))
      .slice(0, 6);
    const maxCoef = Math.max(...topCoefs.map((c) => c.abs_coef), 0.1);
    $("#overviewDriverNote").textContent = `Strongest Logistic Regression drivers in ${
      APP.mode === "full" ? "Full Model" : "Early-Warning Mode"
    }.`;
    $("#overviewFactorBars").innerHTML = topCoefs
      .map(
        (c) => `
        <div class="bar-row">
          <div class="bar-meta">
            <span>${escapeHtml(c.feature)}</span>
            <span class="${c.direction === "risk" ? "text-danger" : "text-teal"}">${
              c.coefficient > 0 ? "+" : ""
            }${c.coefficient.toFixed(2)} (${c.direction === "risk" ? "raises risk" : "protects"})</span>
          </div>
          <div class="bar-track">
            <div class="bar-fill ${c.direction === "risk" ? "risk" : ""}" data-width="${
              (c.abs_coef / maxCoef) * 100
            }%"></div>
          </div>
        </div>`
      )
      .join("");

    requestAnimationFrame(() => {
      $$(".bar-fill[data-width]", $("#page-home")).forEach((el) => {
        el.style.width = el.dataset.width;
      });
    });
  }

  // ---------------- PREDICT PAGE ----------------
  function populateFormOptions() {
    const cats = APP.overview.stats.categories;
    const progSel = $("#inp_program");
    const genSel = $("#inp_gender");
    progSel.innerHTML = cats.program.map((p) => `<option value="${escapeHtml(p)}">${escapeHtml(p)}</option>`).join("");
    genSel.innerHTML = cats.gender.map((g) => `<option value="${escapeHtml(g)}">${escapeHtml(g)}</option>`).join("");

    // Persona buttons
    const strip = $("#personaStrip");
    strip.innerHTML = APP.overview.stats.presets
      .map(
        (p) => `
        <button type="button" class="persona-btn" data-preset="${escapeHtml(p.id)}">
          <strong>${escapeHtml(p.name)}</strong>
          <small>${escapeHtml(p.badge)}</small>
        </button>`
      )
      .join("");

    $$(".persona-btn", strip).forEach((btn) => {
      btn.addEventListener("click", () => applyPreset(btn.dataset.preset, true));
    });
  }

  function applyPreset(presetId, notify = true) {
    const preset = APP.overview.stats.presets.find((p) => p.id === presetId);
    if (!preset) return;
    $$(".persona-btn").forEach((b) => b.classList.toggle("active", b.dataset.preset === presetId));

    Object.entries(preset.values).forEach(([key, val]) => {
      const el = $(`#inp_${key}`);
      if (!el) return;
      if (el.type === "checkbox") {
        el.checked = Boolean(Number(val));
      } else {
        el.value = String(val);
        updateSliderLabel(key, el.value);
      }
    });

    if (notify) toast(`Loaded "${preset.name}" persona`);
    runPrediction();
  }

  function updateSliderLabel(key, val) {
    const badge = $(`#val_${key}`);
    if (!badge) return;
    badge.textContent = SLIDER_FORMATS[key] ? SLIDER_FORMATS[key](val) : val;
  }

  function collectStudentPayload() {
    const form = $("#predictForm");
    const data = {};
    $$("input, select", form).forEach((el) => {
      if (!el.name) return;
      if (el.type === "checkbox") data[el.name] = el.checked ? 1 : 0;
      else if (el.type === "range") data[el.name] = parseFloat(el.value);
      else data[el.name] = el.value;
    });
    return data;
  }

  function updateThresholdTick(thresh) {
    // 0 -> -90deg (left), 0.5 -> 0deg (top), 1 -> +90deg (right)
    const angle = (thresh - 0.5) * 180;
    const tick = $("#threshTick");
    if (tick) tick.style.transform = `rotate(${angle}deg)`;
    const lbl = $("#threshValLabel");
    if (lbl) lbl.textContent = `${Math.round(thresh * 100)}%`;
  }

  async function runPrediction() {
    if (!APP.overview) return;
    const threshold = parseFloat($("#thresholdSlider").value);
    updateThresholdTick(threshold);

    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mode: APP.mode,
          model: APP.model,
          threshold,
          student: collectStudentPayload(),
        }),
      });
      if (!res.ok) return;
      const result = await res.json();
      renderPredictionResult(result);
    } catch (err) {
      console.error(err);
    }
  }

  function renderPredictionResult(res) {
    // Animate radial arc (half circle length ~314.16)
    const arcLen = 314.16;
    const pct = Math.max(0, Math.min(100, res.probability_pct));
    const offset = arcLen * (1 - pct / 100);
    const arc = $("#gaugeArc");
    arc.style.strokeDashoffset = String(offset);

    if (res.risk_band === "high") arc.setAttribute("stroke", "url(#gaugeHigh)");
    else if (res.risk_band === "medium") arc.setAttribute("stroke", "url(#gaugeMed)");
    else arc.setAttribute("stroke", "url(#gaugeLow)");

    animateNumber($("#gaugePercent"), pct, { decimals: 1, suffix: "%", duration: 520 });

    const badge = $("#riskBadge");
    badge.className = `risk-badge ${res.risk_band}`;
    badge.textContent = res.risk_label;

    $("#resultModelTag").textContent = res.model_name;
    $("#decisionLabel").textContent = res.predicted_dropout
      ? "⚠ Flagged for Outreach"
      : "✓ No Alert";
    $("#decisionLabel").className = res.predicted_dropout ? "text-danger" : "text-teal";

    $("#compareLrPct").textContent = `${res.comparison.lr_probability_pct.toFixed(1)}%`;
    $("#compareGbPct").textContent = `${res.comparison.gb_probability_pct.toFixed(1)}%`;

    // Local feature diverging bars
    const maxAbs = Math.max(...res.contributions.map((c) => c.abs_impact), 0.25);
    $("#localFactors").innerHTML = res.contributions
      .map((c) => {
        const wPct = Math.min(48, (c.abs_impact / maxAbs) * 48);
        const left = c.impact >= 0 ? 50 : 50 - wPct;
        const sign = c.impact >= 0 ? "+" : "";
        return `
          <div class="div-row">
            <span class="div-label" title="${escapeHtml(c.feature)}">${escapeHtml(c.feature)}</span>
            <div class="div-track">
              <span class="div-center"></span>
              <span class="div-bar ${c.direction}" style="left:${left}%;width:${wPct}%"></span>
            </div>
            <span class="div-val ${c.direction}">${sign}${c.impact.toFixed(2)}</span>
          </div>`;
      })
      .join("");

    // Action plan recommendations
    $("#recommendationsList").innerHTML = res.recommendations
      .map(
        (r) => `
        <div class="rec-item ${escapeHtml(r.priority)}">
          <div class="rec-head">
            <strong>${escapeHtml(r.title)}</strong>
            <span class="rec-cat">${escapeHtml(r.category)}</span>
          </div>
          <p>${escapeHtml(r.detail)}</p>
        </div>`
      )
      .join("");
  }

  // ---------------- BATCH SCREENING ----------------
  async function handleBatchFile(file) {
    if (!file) return;
    const formData = new FormData();
    formData.append("file", file);
    formData.append("mode", APP.mode);
    formData.append("model", $("#batchModelSelect").value);
    formData.append("threshold", $("#batchThresholdInput").value);

    toast(`Screening ${file.name}…`);
    try {
      const res = await fetch("/api/predict-batch", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) {
        toast(data.error || "Batch screening failed.", "error");
        return;
      }
      APP.batchRows = data.rows;
      APP.batchFilter = "all";
      $$(".filter-pill").forEach((p) => p.classList.toggle("active", p.dataset.filter === "all"));

      $("#batchResultsArea").classList.remove("hidden");
      animateNumber($("#batchTotal"), data.summary.total);
      animateNumber($("#batchHigh"), data.summary.high_risk);
      animateNumber($("#batchMed"), data.summary.moderate_risk);
      animateNumber($("#batchAvg"), data.summary.avg_risk_pct, { decimals: 1, suffix: "%" });
      $("#batchDistMeta").textContent = `${data.summary.model_name} • ${
        data.summary.mode === "full" ? "Full Model" : "Early-Warning"
      } • Flagged ${data.summary.flagged_count} of ${data.summary.total} students at ≥${Math.round(
        data.summary.threshold * 100
      )}%`;

      renderHistogram(data.histogram);
      renderBatchTable();
      toast(`Screened ${data.summary.total} students successfully!`, "success");
    } catch (err) {
      toast("Network error while screening CSV.", "error");
    }
  }

  function renderHistogram(bins) {
    const maxCnt = Math.max(...bins.map((b) => b.count), 1);
    const wrap = $("#batchHistogram");
    wrap.innerHTML = bins
      .map((b, i) => {
        const h = Math.max(4, (b.count / maxCnt) * 125);
        const color = i >= 6 ? "#dc2626" : i >= 3 ? "#d97706" : "#0d9488";
        return `
          <div class="hist-col">
            <span class="hist-count">${b.count}</span>
            <div class="hist-bar" data-h="${h}px" style="height:4px;background:${color}"></div>
            <span class="hist-label">${b.range}</span>
          </div>`;
      })
      .join("");
    requestAnimationFrame(() => {
      $$(".hist-bar", wrap).forEach((bar) => (bar.style.height = bar.dataset.h));
    });
  }

  function renderBatchTable() {
    const rows =
      APP.batchFilter === "all"
        ? APP.batchRows
        : APP.batchRows.filter((r) => r.risk_band === APP.batchFilter);
    $("#batchTableBody").innerHTML = rows
      .map(
        (r) => `
        <tr>
          <td><strong>${escapeHtml(r.student_id)}</strong></td>
          <td>${escapeHtml(r.program)}</td>
          <td>${r.attendance_pct.toFixed(1)}%</td>
          <td>${r.final_gpa === null ? "—" : r.final_gpa.toFixed(2)}</td>
          <td>${r.stress_index.toFixed(1)}</td>
          <td>${r.part_time_job_hours}</td>
          <td><strong>${r.probability_pct.toFixed(1)}%</strong></td>
          <td><span class="risk-badge ${r.risk_band}">${escapeHtml(r.risk_label)}</span></td>
        </tr>`
      )
      .join("");
  }

  function exportBatchCsv() {
    if (!APP.batchRows.length) return;
    const headers = [
      "student_id",
      "program",
      "attendance_pct",
      "final_gpa",
      "stress_index",
      "part_time_job_hours",
      "probability_pct",
      "risk_label",
      "flagged",
    ];
    const csvLines = [headers.join(",")];
    APP.batchRows.forEach((r) => {
      csvLines.push(
        headers
          .map((h) => {
            const val = r[h] === null || r[h] === undefined ? "" : String(r[h]);
            return val.includes(",") ? `"${val}"` : val;
          })
          .join(",")
      );
    });
    const blob = new Blob([csvLines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `eduguard_screened_${APP.mode}.csv`;
    a.click();
    URL.revokeObjectURL(url);
    toast("Exported screened watchlist CSV", "success");
  }

  // ---------------- INSIGHTS PAGE ----------------
  function renderInsights() {
    if (!APP.overview) return;
    const modes = APP.overview.metrics.modes;
    const m = modes[APP.mode];
    const fullLr = modes.full.leaderboard.find((r) => r.model === "Logistic Regression");
    const earlyLr = modes.early.leaderboard.find((r) => r.model === "Logistic Regression");
    const lr = m.leaderboard.find((r) => r.model === "Logistic Regression");
    const gb = m.leaderboard.find((r) => r.model === "Gradient Boosting");

    $("#insightLrAuc").textContent = lr.roc_auc.toFixed(4);
    $("#insightLrRecall").textContent = `${(lr.recall * 100).toFixed(1)}%`;
    $("#insightLrTunedF1").textContent = lr.tuned_f1 ? lr.tuned_f1.toFixed(4) : lr.f1.toFixed(4);

    $("#insightGbAuc").textContent = gb.roc_auc.toFixed(4);
    $("#insightGbPrec").textContent = `${(gb.precision * 100).toFixed(1)}%`;
    $("#insightGbF1").textContent = gb.f1.toFixed(4);

    const drop = ((fullLr.roc_auc - earlyLr.roc_auc) * 100).toFixed(1);
    $("#leakageSummary").textContent = `Without Final GPA, Logistic Regression ROC-AUC moves from ${fullLr.roc_auc.toFixed(
      4
    )} to ${earlyLr.roc_auc.toFixed(4)} (${drop >= 0 ? "−" : "+"}${Math.abs(drop)} pts). Always use Early-Warning mode when predicting mid-semester before final grades exist.`;

    $("#leaderboardSubtitle").textContent = `${m.label} • Train: ${m.train_size.toLocaleString()} rows • Test: ${m.test_size.toLocaleString()} rows • ${m.feature_count} features.`;

    renderLeaderboard(m.leaderboard);
    renderRocChart(m);
    renderCmTabs(m);
    renderConfusionMatrix(m, APP.cmModel);
    renderGlobalFactors(m);
  }

  function renderLeaderboard(rows) {
    const sorted = [...rows].sort((a, b) => {
      const av = a[APP.sortKey] ?? 0;
      const bv = b[APP.sortKey] ?? 0;
      return APP.sortDir === "desc" ? bv - av : av - bv;
    });
    $("#leaderboardBody").innerHTML = sorted
      .map((r) => {
        let badge = "";
        if (r.model === "Logistic Regression") badge = `<span class="table-badge teal">Best Recall</span>`;
        else if (r.model === "Gradient Boosting") badge = `<span class="table-badge navy">Best F1</span>`;
        const topCls = r.model === "Logistic Regression" || r.model === "Gradient Boosting" ? "top-model" : "";
        return `
          <tr class="${topCls}">
            <td><strong>${escapeHtml(r.model)}</strong>${badge}</td>
            <td>${r.cv_roc_auc.toFixed(4)}</td>
            <td>${r.cv_f1.toFixed(4)}</td>
            <td>${r.accuracy.toFixed(4)}</td>
            <td>${r.precision.toFixed(4)}</td>
            <td>${r.recall.toFixed(4)}</td>
            <td>${r.f1.toFixed(4)}</td>
            <td><strong>${r.roc_auc.toFixed(4)}</strong></td>
            <td>${r.pr_auc.toFixed(4)}</td>
          </tr>`;
      })
      .join("");
  }

  function renderRocChart(m) {
    const W = 460, H = 315, PL = 58, PR = 22, PT = 18, PB = 44;
    const xScale = (x) => PL + x * (W - PL - PR);
    const yScale = (y) => H - PB - y * (H - PT - PB);

    const gridLines = [0, 0.25, 0.5, 0.75, 1]
      .map((v) => {
        const y = yScale(v);
        const x = xScale(v);
        return `
          <line x1="${PL}" y1="${y}" x2="${W - PR}" y2="${y}" stroke="#e8eef5" stroke-width="1" />
          <text x="${PL - 9}" y="${y + 4}" font-size="10" fill="#64748b" text-anchor="end">${v.toFixed(2)}</text>
          <text x="${x}" y="${H - PB + 16}" font-size="10" fill="#64748b" text-anchor="middle">${v.toFixed(2)}</text>`;
      })
      .join("");

    const names = m.leaderboard.map((r) => r.model);
    const paths = names
      .map((name, idx) => {
        const pts = m.roc_curves[name] || [];
        const d = pts.map((p, i) => `${i === 0 ? "M" : "L"}${xScale(p.x).toFixed(1)},${yScale(p.y).toFixed(1)}`).join(" ");
        return `<path class="roc-path" data-model="${escapeHtml(name)}" d="${d}" stroke="${ROC_COLORS[idx % ROC_COLORS.length]}" />`;
      })
      .join("");

    const midY = (PT + (H - PB)) / 2;
    $("#rocChartWrap").innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" aria-label="ROC curve comparison">
        ${gridLines}
        <line x1="${xScale(0)}" y1="${yScale(0)}" x2="${xScale(1)}" y2="${yScale(1)}" stroke="#94a3b8" stroke-dasharray="5 5" stroke-width="1.3" />
        ${paths}
        <text x="${(PL + W - PR) / 2}" y="${H - 8}" font-size="11" font-weight="600" fill="#334155" text-anchor="middle">False Positive Rate</text>
        <text x="14" y="${midY}" font-size="11" font-weight="600" fill="#334155" text-anchor="middle" transform="rotate(-90 14 ${midY})">True Positive Rate</text>
      </svg>`;

    const legend = $("#rocLegend");
    legend.innerHTML = names
      .map((name, idx) => {
        const auc = m.leaderboard.find((r) => r.model === name).roc_auc.toFixed(3);
        return `
          <button type="button" class="roc-legend-item" data-model="${escapeHtml(name)}">
            <span class="roc-swatch" style="background:${ROC_COLORS[idx % ROC_COLORS.length]}"></span>
            ${escapeHtml(name)} (${auc})
          </button>`;
      })
      .join("");

    $$(".roc-legend-item", legend).forEach((item) => {
      item.addEventListener("mouseenter", () => {
        const target = item.dataset.model;
        $$(".roc-path").forEach((p) => {
          p.classList.toggle("spotlight", p.dataset.model === target);
          p.classList.toggle("dimmed", p.dataset.model !== target);
        });
      });
      item.addEventListener("mouseleave", () => {
        $$(".roc-path").forEach((p) => p.classList.remove("spotlight", "dimmed"));
      });
    });
  }

  function renderCmTabs(m) {
    const names = m.leaderboard.map((r) => r.model);
    if (!names.includes(APP.cmModel)) APP.cmModel = names[0];
    const tabs = $("#cmTabs");
    tabs.innerHTML = names
      .map(
        (n) => `<button type="button" class="cm-tab ${n === APP.cmModel ? "active" : ""}" data-cm="${escapeHtml(n)}">${escapeHtml(n)}</button>`
      )
      .join("");
    $$(".cm-tab", tabs).forEach((btn) => {
      btn.addEventListener("click", () => {
        APP.cmModel = btn.dataset.cm;
        $$(".cm-tab", tabs).forEach((b) => b.classList.toggle("active", b.dataset.cm === APP.cmModel));
        renderConfusionMatrix(m, APP.cmModel);
      });
    });
  }

  function renderConfusionMatrix(m, modelName) {
    const cm = m.confusion_matrices[modelName] || [[0, 0], [0, 0]];
    const [[tn, fp], [fn, tp]] = cm;
    $("#cmGrid").innerHTML = `
      <div></div>
      <div class="cm-axis">Predicted: Stay (0)</div>
      <div class="cm-axis">Predicted: Dropout (1)</div>
      <div class="cm-axis">Actual:<br/>Stay (0)</div>
      <div class="cm-cell good"><strong>${tn.toLocaleString()}</strong><span>True Negative</span></div>
      <div class="cm-cell warn"><strong>${fp.toLocaleString()}</strong><span>False Alarm (FP)</span></div>
      <div class="cm-axis">Actual:<br/>Dropout (1)</div>
      <div class="cm-cell miss"><strong>${fn.toLocaleString()}</strong><span>Missed Dropout (FN)</span></div>
      <div class="cm-cell good"><strong>${tp.toLocaleString()}</strong><span>Caught Dropout (TP)</span></div>
    `;
    const totalDrop = tp + fn;
    const caughtPct = totalDrop > 0 ? ((tp / totalDrop) * 100).toFixed(1) : "0.0";
    $("#cmExplain").innerHTML = `<strong>${escapeHtml(modelName)}</strong> caught <strong>${tp}</strong> out of <strong>${totalDrop}</strong> actual dropouts (${caughtPct}%) and raised <strong>${fp}</strong> false alarms.`;
  }

  function renderGlobalFactors(m) {
    const coefs = m.lr_coefficients.slice(0, 12);
    const maxC = Math.max(...coefs.map((c) => c.abs_coef), 0.1);
    $("#globalCoefBars").innerHTML = coefs
      .map((c) => {
        const wPct = Math.min(48, (c.abs_coef / maxC) * 48);
        const left = c.coefficient >= 0 ? 50 : 50 - wPct;
        const sign = c.coefficient >= 0 ? "+" : "";
        return `
          <div class="div-row">
            <span class="div-label" title="${escapeHtml(c.feature)}">${escapeHtml(c.feature)}</span>
            <div class="div-track">
              <span class="div-center"></span>
              <span class="div-bar ${c.direction}" style="left:${left}%;width:${wPct}%"></span>
            </div>
            <span class="div-val ${c.direction}">${sign}${c.coefficient.toFixed(2)}</span>
          </div>`;
      })
      .join("");

    const imps = m.gb_importances.slice(0, 10);
    const maxImp = Math.max(...imps.map((i) => i.importance), 0.01);
    $("#gbImportanceBars").innerHTML = imps
      .map(
        (i) => `
        <div class="bar-row">
          <div class="bar-meta">
            <span>${escapeHtml(i.feature)}</span>
            <span>${(i.importance * 100).toFixed(1)}%</span>
          </div>
          <div class="bar-track">
            <div class="bar-fill navy" data-width="${(i.importance / maxImp) * 100}%"></div>
          </div>
        </div>`
      )
      .join("");
    requestAnimationFrame(() => {
      $$(".bar-fill[data-width]", $("#gbImportanceBars")).forEach((el) => (el.style.width = el.dataset.width));
    });
  }

  // ---------------- RETRAIN PAGE ----------------
  function renderActiveMeta() {
    if (!APP.overview) return;
    const m = APP.overview.metrics;
    const dt = new Date(m.trained_at);
    const sourceText =
      m.data_source === "demo"
        ? "Calibrated Demo Dataset"
        : m.data_source === "uploaded"
        ? "Uploaded students.csv"
        : "Local data/students.csv";
    $("#activeDatasetMeta").innerHTML = `
      <div class="meta-tile"><span>Dataset Source</span><strong>${sourceText}</strong></div>
      <div class="meta-tile"><span>Total Records</span><strong>${m.total_rows.toLocaleString()}</strong></div>
      <div class="meta-tile"><span>Dropout / Retained</span><strong>${m.dropout_count.toLocaleString()} / ${m.retained_count.toLocaleString()}</strong></div>
      <div class="meta-tile"><span>Last Trained</span><strong>${dt.toLocaleString()}</strong></div>
    `;
  }

  async function handleRetrainFile(file) {
    if (!file) return;
    const stepper = $("#retrainStepper");
    const status = $("#retrainStatusMsg");
    stepper.classList.remove("hidden");
    status.classList.add("hidden");

    const stepItems = $$(".step-item", stepper);
    stepItems.forEach((s) => s.classList.remove("active", "done"));
    stepItems[0].classList.add("active");

    let stepIdx = 0;
    const progressTimer = setInterval(() => {
      if (stepIdx < 2) {
        stepItems[stepIdx].classList.remove("active");
        stepItems[stepIdx].classList.add("done");
        stepIdx += 1;
        stepItems[stepIdx].classList.add("active");
      }
    }, 2200);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch("/api/retrain", { method: "POST", body: formData });
      const data = await res.json();
      clearInterval(progressTimer);

      if (!res.ok) {
        stepItems.forEach((s) => s.classList.remove("active", "done"));
        status.className = "status-banner error";
        status.textContent = data.error || "Retraining failed.";
        status.classList.remove("hidden");
        toast(data.error || "Retraining failed.", "error");
        return;
      }

      stepItems.forEach((s) => {
        s.classList.remove("active");
        s.classList.add("done");
      });
      APP.overview = { metrics: data.metrics, stats: data.stats };
      populateFormOptions();
      updateSourcePill();
      renderOverview();
      renderInsights();
      renderActiveMeta();

      status.className = "status-banner success";
      status.textContent = `✓ Retrained on ${data.metrics.total_rows.toLocaleString()} rows! Full LR ROC-AUC: ${
        data.metrics.modes.full.leaderboard.find((r) => r.model === "Logistic Regression").roc_auc
      } • Early LR ROC-AUC: ${
        data.metrics.modes.early.leaderboard.find((r) => r.model === "Logistic Regression").roc_auc
      }`;
      status.classList.remove("hidden");
      toast("Live models updated with your dataset!", "success");
    } catch (err) {
      clearInterval(progressTimer);
      status.className = "status-banner error";
      status.textContent = "Network error while retraining models.";
      status.classList.remove("hidden");
      toast("Retrain request failed.", "error");
    }
  }

  // ---------------- DROPZONE HELPER ----------------
  function setupDropzone(zoneEl, inputEl, browseBtn, onFile) {
    if (!zoneEl || !inputEl) return;
    browseBtn?.addEventListener("click", (e) => {
      e.stopPropagation();
      inputEl.click();
    });
    zoneEl.addEventListener("click", (e) => {
      if (e.target.closest("select, input, button, label")) return;
      inputEl.click();
    });
    inputEl.addEventListener("change", () => {
      if (inputEl.files[0]) onFile(inputEl.files[0]);
      inputEl.value = "";
    });
    ["dragenter", "dragover"].forEach((ev) =>
      zoneEl.addEventListener(ev, (e) => {
        e.preventDefault();
        zoneEl.classList.add("dragover");
      })
    );
    ["dragleave", "drop"].forEach((ev) =>
      zoneEl.addEventListener(ev, (e) => {
        e.preventDefault();
        zoneEl.classList.remove("dragover");
      })
    );
    zoneEl.addEventListener("drop", (e) => {
      const f = e.dataTransfer?.files?.[0];
      if (f) onFile(f);
    });
  }

  // ---------------- BIND EVENTS ----------------
  function bindEvents() {
    // Navigation clicks
    document.body.addEventListener("click", (e) => {
      const navTarget = e.target.closest("[data-nav]");
      if (navTarget) {
        e.preventDefault();
        navigateTo(navTarget.dataset.nav);
      }
    });

    $("#mobileMenuBtn")?.addEventListener("click", () => {
      $(".nav-links").classList.toggle("open");
    });

    // Global mode switcher
    $$(".mode-seg-btn").forEach((btn) =>
      btn.addEventListener("click", () => setMode(btn.dataset.mode))
    );

    // Model selector inside Predict page
    $$(".choice-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        APP.model = btn.dataset.model;
        $$(".choice-pill").forEach((b) => b.classList.toggle("active", b.dataset.model === APP.model));
        if (APP.overview) {
          const m = APP.overview.metrics.modes[APP.mode];
          const t = APP.model === "lr" ? m.best_lr_threshold : 0.50;
          $("#thresholdSlider").value = t;
        }
        runPrediction();
      });
    });

    // Live slider/input updates
    const form = $("#predictForm");
    form.addEventListener("input", (e) => {
      const el = e.target;
      if (el.type === "range" && el.name) {
        updateSliderLabel(el.name, el.value);
      }
      clearTimeout(APP.predictTimer);
      APP.predictTimer = setTimeout(runPrediction, 110);
    });
    form.addEventListener("change", () => {
      clearTimeout(APP.predictTimer);
      APP.predictTimer = setTimeout(runPrediction, 60);
    });
    form.addEventListener("submit", (e) => {
      e.preventDefault();
      runPrediction();
    });

    $("#thresholdSlider").addEventListener("input", () => {
      clearTimeout(APP.predictTimer);
      APP.predictTimer = setTimeout(runPrediction, 80);
    });

    // Batch screening
    setupDropzone($("#batchDropzone"), $("#batchFileInput"), $("#batchBrowseBtn"), handleBatchFile);
    $$(".filter-pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        APP.batchFilter = pill.dataset.filter;
        $$(".filter-pill").forEach((p) => p.classList.toggle("active", p === pill));
        renderBatchTable();
      });
    });
    $("#downloadBatchBtn")?.addEventListener("click", exportBatchCsv);

    // Sortable leaderboard
    $$("#leaderboardTable th[data-sort]").forEach((th) => {
      th.addEventListener("click", () => {
        const key = th.dataset.sort;
        if (APP.sortKey === key) APP.sortDir = APP.sortDir === "desc" ? "asc" : "desc";
        else {
          APP.sortKey = key;
          APP.sortDir = "desc";
        }
        if (APP.overview) renderLeaderboard(APP.overview.metrics.modes[APP.mode].leaderboard);
      });
    });

    // Retrain page
    setupDropzone($("#retrainDropzone"), $("#retrainFileInput"), $("#retrainBrowseBtn"), handleRetrainFile);
    $("#copySnippetBtn")?.addEventListener("click", () => {
      const code = $("#jupyterSnippet").textContent;
      navigator.clipboard
        ?.writeText(code)
        .then(() => toast("Copied Jupyter export command!", "success"))
        .catch(() => toast("Copy failed — select text manually.", "error"));
    });

    window.addEventListener("resize", moveNavIndicator);
    window.addEventListener("hashchange", () => {
      const h = location.hash.replace("#", "");
      if (h) navigateTo(h);
    });
  }

  // ---------------- BOOT ----------------
  document.addEventListener("DOMContentLoaded", () => {
    bindEvents();
    const initialHash = location.hash.replace("#", "");
    if (["home", "predict", "batch", "insights", "retrain"].includes(initialHash)) {
      navigateTo(initialHash);
    } else {
      moveNavIndicator();
    }
    loadOverview();
  });
})();
