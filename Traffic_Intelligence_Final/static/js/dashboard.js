/**
 * AI Vehicle Traffic Management System - Web Dashboard Controller
 * Handles real-time telemetry polling, dynamic UI updates, Chart.js visualizations,
 * video playback controls, settings configuration, and emergency event triggers.
 */

// Global Chart Instances
let chartApproach = null;
let chartClass = null;
let chartTrend = null;
let chartComparison = null;

// Polling interval handle
let pollInterval = null;

document.addEventListener("DOMContentLoaded", () => {
    initLiveClock();
    initCharts();
    setupEventListeners();
    fetchConfig();
    startTelemetryPolling();
});

// ---------------------------------------------------------------------------
// 1. Clock & Basic Telemetry Setup
// ---------------------------------------------------------------------------
function initLiveClock() {
    const clockEl = document.getElementById("live-clock");
    const update = () => {
        const now = new Date();
        clockEl.textContent = now.toTimeString().split(" ")[0];
    };
    update();
    setInterval(update, 1000);
}

function startTelemetryPolling() {
    fetchStatus();
    // Poll telemetry every 450ms for smooth live responsiveness
    pollInterval = setInterval(fetchStatus, 450);
}

// ---------------------------------------------------------------------------
// 2. Main API Status Poller
// ---------------------------------------------------------------------------
async function fetchStatus() {
    try {
        const res = await fetch("/api/status");
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        updateDashboardUI(data);
    } catch (err) {
        console.warn("[Dashboard Poller] Status fetch warning:", err);
    }
}

function updateDashboardUI(data) {
    if (!data) return;

    const { overview, signals, lanes, congestion, emergency_alerts, analytics } = data;

    // A. Update Overview Cards
    if (overview) {
        document.getElementById("kpi-total-detected").textContent = overview.total_vehicles_detected || 0;
        document.getElementById("kpi-total-crossed").textContent = `Passed: ${overview.total_vehicles_crossed || 0}`;
        document.getElementById("kpi-total-queued").textContent = overview.total_vehicles_queued || 0;
        document.getElementById("kpi-congestion-level").textContent = overview.overall_congestion || "Low";

        // Congestion bar fill
        const fillEl = document.getElementById("kpi-congestion-fill");
        fillEl.style.width = `${Math.min(100, overview.congestion_percentage || 0)}%`;
        fillEl.style.backgroundColor = overview.congestion_color || "#06d6a0";

        // Active approach & countdown
        const activeApp = (overview.active_approach || "north").toUpperCase();
        document.getElementById("kpi-active-approach").textContent = activeApp;
        document.getElementById("kpi-signal-phase").textContent = `PHASE: ${overview.current_phase || "GREEN"}`;
        document.getElementById("kpi-countdown").textContent = `${Math.ceil(overview.remaining_seconds || 0)}s`;
    }

    // B. Update 4-Way Approach Cards
    if (lanes && signals && signals.signals) {
        const approaches = ["north", "east", "south", "west"];
        const sigStates = signals.signals;

        approaches.forEach((app) => {
            const lane = lanes[app] || {};
            const state = sigStates[app] || "RED";
            const cardEl = document.getElementById(`card-${app}`);

            // Text metrics
            const qEl = document.getElementById(`${app}-queue`);
            if (qEl) qEl.textContent = lane.queue_count || 0;
            const wEl = document.getElementById(`${app}-wait`);
            if (wEl) wEl.textContent = `${lane.average_wait_time || 0}s`;
            const cEl = document.getElementById(`${app}-crossed`);
            if (cEl) cEl.textContent = lane.crossed_count || 0;
            const pEl = document.getElementById(`${app}-pce`);
            if (pEl) pEl.textContent = lane.pce_score ? lane.pce_score.toFixed(1) : "0.0";

            // Congestion badge
            const congBadge = document.getElementById(`${app}-cong`);
            if (congBadge && congestion && congestion.approaches) {
                const appCong = congestion.approaches[app] || {};
                const level = appCong.level || "Low";
                congBadge.textContent = level;
                congBadge.className = `badge-cong ${level.toLowerCase()}`;
            }

            // Signal lights widget
            const lightsContainer = document.getElementById(`lights-${app}`);
            if (lightsContainer) {
                const lRed = lightsContainer.querySelector(".light.red");
                const lYel = lightsContainer.querySelector(".light.yellow");
                const lGrn = lightsContainer.querySelector(".light.green");

                lRed.classList.remove("active");
                lYel.classList.remove("active");
                lGrn.classList.remove("active");

                if (state === "GREEN") lGrn.classList.add("active");
                else if (state === "YELLOW") lYel.classList.add("active");
                else lRed.classList.add("active");
            }

            // Highlight card
            if (cardEl) {
                cardEl.classList.remove("active-approach-green", "active-approach-emergency");
                if (lane.has_emergency) {
                    cardEl.classList.add("active-approach-emergency");
                } else if (state === "GREEN") {
                    cardEl.classList.add("active-approach-green");
                }
            }
        });
    }

    // C. Update Signal Timing Engine Panel
    if (signals) {
        const remSec = Math.ceil(signals.remaining_seconds || 0);
        document.getElementById("panel-countdown").textContent = remSec.toString().padStart(2, "0");
        document.getElementById("panel-phase-badge").textContent = `${signals.phase} PHASE`;
        
        // Color phase badge
        const badgeEl = document.getElementById("panel-phase-badge");
        if (signals.phase === "GREEN") {
            badgeEl.style.background = "rgba(6, 214, 160, 0.2)";
            badgeEl.style.color = "#06d6a0";
        } else if (signals.phase === "YELLOW") {
            badgeEl.style.background = "rgba(255, 209, 102, 0.2)";
            badgeEl.style.color = "#ffd166";
        } else {
            badgeEl.style.background = "rgba(239, 71, 111, 0.2)";
            badgeEl.style.color = "#ef476f";
        }

        document.getElementById("panel-active-approach").textContent = (signals.active_approach || "north").toUpperCase();
        document.getElementById("panel-next-approach").textContent = (signals.next_approach || "east").toUpperCase();
        document.getElementById("panel-allocated-time").textContent = `${signals.allocated_duration || 0}s`;

        // Update AI Decision Rationale
        if (signals.reason) {
            document.getElementById("ai-rationale-text").textContent = signals.reason;
        }

        // Mode buttons state
        const isAdaptive = signals.mode === "adaptive";
        document.getElementById("btn-mode-adaptive").classList.toggle("active", isAdaptive);
        document.getElementById("btn-mode-fixed").classList.toggle("active", !isAdaptive);
        document.getElementById("kpi-mode-label").textContent = `Mode: ${isAdaptive ? "Adaptive Dynamic" : "Fixed-Time Cycle"}`;
    }

    // D. Update Emergency Banner & Alerts Table
    updateEmergencyUI(emergency_alerts);

    // E. Update Charts
    if (analytics) {
        updateCharts(analytics);
    }
}

// ---------------------------------------------------------------------------
// 3. Emergency Alerts UI
// ---------------------------------------------------------------------------
function updateEmergencyUI(alerts) {
    const banner = document.getElementById("emergency-banner");
    const bannerText = document.getElementById("emergency-banner-text");
    const tbody = document.getElementById("emergency-log-body");

    if (!alerts || alerts.length === 0) {
        banner.style.display = "none";
        tbody.innerHTML = '<tr><td colspan="5" class="text-center text-muted">No active emergency alerts recorded.</td></tr>';
        return;
    }

    // Check for active alerts
    const active = alerts.find(a => (a.status || "").toLowerCase().includes("active"));
    if (active) {
        banner.style.display = "flex";
        bannerText.textContent = `${active.vehicle_type} approaching on ${(active.approach || "north").toUpperCase()} Approach - Clearing Traffic Safely!`;
    } else {
        banner.style.display = "none";
    }

    // Populate table rows
    let html = "";
    alerts.slice(0, 8).forEach(alert => {
        const isAct = (alert.status || "").toLowerCase().includes("active");
        const statusBadge = isAct
            ? '<span class="badge" style="background:#ff2a5f;color:#fff;">Active Preemption</span>'
            : `<span class="badge" style="background:rgba(6,214,160,0.15);color:#06d6a0;">${alert.status}</span>`;

        html += `
            <tr>
                <td>${alert.timestamp || "--:--"}</td>
                <td><strong>${alert.vehicle_type}</strong></td>
                <td>${(alert.approach || "").toUpperCase()}</td>
                <td>${alert.confidence ? alert.confidence + "%" : "98%"}</td>
                <td>${statusBadge}</td>
            </tr>
        `;
    });
    tbody.innerHTML = html;
}

// ---------------------------------------------------------------------------
// 4. Chart.js Initialization & Updates
// ---------------------------------------------------------------------------
function initCharts() {
    Chart.defaults.color = "#94a3b8";
    Chart.defaults.font.family = "'Inter', sans-serif";

    // Chart 1: Approach Queues (Bar Chart)
    const ctxApp = document.getElementById("chart-approach");
    if (ctxApp) {
        chartApproach = new Chart(ctxApp, {
            type: "bar",
            data: {
                labels: ["North", "East", "South", "West"],
                datasets: [
                    {
                        label: "Queued",
                        data: [0, 0, 0, 0],
                        backgroundColor: "rgba(255, 209, 102, 0.8)",
                        borderRadius: 4
                    },
                    {
                        label: "Cleared",
                        data: [0, 0, 0, 0],
                        backgroundColor: "rgba(6, 214, 160, 0.8)",
                        borderRadius: 4
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { position: "top", labels: { boxWidth: 10 } } },
                scales: {
                    x: { grid: { display: false } },
                    y: { beginAtZero: true, grid: { color: "rgba(255,255,255,0.05)" } }
                }
            }
        });
    }

    // Chart 2: Vehicle Classes (Donut Chart)
    const ctxClass = document.getElementById("chart-class");
    if (ctxClass) {
        chartClass = new Chart(ctxClass, {
            type: "doughnut",
            data: {
                labels: ["Cars", "Motorcycles", "Buses", "Trucks", "Ambulances", "Fire Engines"],
                datasets: [{
                    data: [1, 1, 1, 1, 0, 0],
                    backgroundColor: ["#23aff5", "#ffd166", "#cd32cd", "#ff9632", "#ff0000", "#ff4444"],
                    borderWidth: 0
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { position: "right", labels: { boxWidth: 10, font: { size: 10 } } } },
                cutout: "65%"
            }
        });
    }

    // Chart 3: Congestion Trend (Line Chart)
    const ctxTrend = document.getElementById("chart-trend");
    if (ctxTrend) {
        chartTrend = new Chart(ctxTrend, {
            type: "line",
            data: {
                labels: [],
                datasets: [{
                    label: "Congestion %",
                    data: [],
                    borderColor: "#48cae4",
                    backgroundColor: "rgba(72, 202, 228, 0.1)",
                    fill: true,
                    tension: 0.3,
                    borderWidth: 2,
                    pointRadius: 0
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    x: { display: false },
                    y: { min: 0, max: 100, grid: { color: "rgba(255,255,255,0.05)" } }
                }
            }
        });
    }

    // Chart 4: Mode Comparison (Grouped Bar Chart)
    const ctxComp = document.getElementById("chart-comparison");
    if (ctxComp) {
        chartComparison = new Chart(ctxComp, {
            type: "bar",
            data: {
                labels: ["Wait (s)", "Max Queue", "Throughput"],
                datasets: [
                    {
                        label: "Fixed-Time",
                        data: [28.5, 12, 14.2],
                        backgroundColor: "rgba(239, 71, 111, 0.75)",
                        borderRadius: 4
                    },
                    {
                        label: "Adaptive",
                        data: [16.4, 7, 21.8],
                        backgroundColor: "rgba(6, 214, 160, 0.8)",
                        borderRadius: 4
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { position: "top", labels: { boxWidth: 10 } } },
                scales: {
                    x: { grid: { display: false } },
                    y: { beginAtZero: true, grid: { color: "rgba(255,255,255,0.05)" } }
                }
            }
        });
    }
}

function updateCharts(analytics) {
    // 1. Approach Queues
    if (chartApproach && analytics.approach_chart) {
        chartApproach.data.datasets[0].data = analytics.approach_chart.queues;
        chartApproach.data.datasets[1].data = analytics.approach_chart.crossed;
        chartApproach.update("none");
    }

    // 2. Vehicle Classes
    if (chartClass && analytics.class_chart) {
        const sum = analytics.class_chart.data.reduce((a, b) => a + b, 0);
        chartClass.data.datasets[0].data = sum > 0 ? analytics.class_chart.data : [1, 1, 1, 1, 0, 0];
        chartClass.update("none");
    }

    // 3. Trend
    if (chartTrend && analytics.trend_chart) {
        chartTrend.data.labels = analytics.trend_chart.labels;
        chartTrend.data.datasets[0].data = analytics.trend_chart.congestion;
        chartTrend.update("none");
    }

    // 4. Comparison
    if (chartComparison && analytics.comparison_chart) {
        chartComparison.data.datasets[0].data = analytics.comparison_chart.fixed;
        chartComparison.data.datasets[1].data = analytics.comparison_chart.adaptive;
        chartComparison.update("none");

        // Efficiency Badge
        const effBadge = document.getElementById("efficiency-badge");
        if (effBadge && analytics.comparison_chart.delay_reduction_pct !== undefined) {
            effBadge.innerHTML = `<i class="fa-solid fa-bolt"></i> ${analytics.comparison_chart.delay_reduction_pct}% Delay Reduction vs Fixed`;
        }
    }
}

// ---------------------------------------------------------------------------
// 5. User Controls & Event Listeners
// ---------------------------------------------------------------------------
function setupEventListeners() {
    // Play / Pause / Reset
    document.getElementById("btn-play").addEventListener("click", () => postControl("start"));
    document.getElementById("btn-pause").addEventListener("click", () => postControl("pause"));
    document.getElementById("btn-reset").addEventListener("click", () => postControl("reset"));

    // Mode Buttons
    document.getElementById("btn-mode-adaptive").addEventListener("click", () => setMode("adaptive"));
    document.getElementById("btn-mode-fixed").addEventListener("click", () => setMode("fixed"));

    // Source Selector
    document.getElementById("source-select").addEventListener("change", (e) => {
        setSource(e.target.value);
    });

    // Upload Video Button
    const fileInput = document.getElementById("video-file-input");
    document.getElementById("btn-upload-trigger").addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", handleVideoUpload);

    // Emergency Simulation Trigger
    document.getElementById("btn-trigger-emergency").addEventListener("click", () => {
        const approach = document.getElementById("emer-approach-select").value;
        triggerEmergencySimulation(approach);
    });

    // Toggle Polygons / Stop Lines
    document.getElementById("toggle-polygons").addEventListener("change", (e) => {
        updateConfigSetting({ show_polygons: e.target.checked });
    });
    document.getElementById("toggle-stoplines").addEventListener("change", (e) => {
        updateConfigSetting({ show_stop_lines: e.target.checked });
    });

    // Modal Events
    const modal = document.getElementById("settings-modal");
    document.getElementById("btn-open-settings").addEventListener("click", () => {
        fetchConfig();
        modal.style.display = "flex";
    });
    document.getElementById("btn-close-modal").addEventListener("click", () => modal.style.display = "none");
    document.getElementById("btn-cancel-modal").addEventListener("click", () => modal.style.display = "none");
    document.getElementById("settings-form").addEventListener("submit", handleSaveSettings);
}

// Control Action Helper
async function postControl(action) {
    try {
        const res = await fetch(`/api/control/${action}`, { method: "POST" });
        const data = await res.json();
        showToast(data.message || `Action ${action} executed.`);
    } catch (err) {
        showToast(`Failed to execute ${action}: ${err.message}`, "danger");
    }
}

// Set Mode
async function setMode(mode) {
    try {
        const res = await fetch("/api/mode", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ mode })
        });
        const data = await res.json();
        showToast(data.message);
    } catch (err) {
        showToast(`Failed to switch mode: ${err.message}`, "danger");
    }
}

// Set Source
async function setSource(source) {
    try {
        const res = await fetch("/api/source", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ source })
        });
        const data = await res.json();
        document.getElementById("source-badge").textContent = `SOURCE: ${source.toUpperCase()}`;
        showToast(data.message);
        retryStream();
    } catch (err) {
        showToast(`Failed to change source: ${err.message}`, "danger");
    }
}

// Upload Video File
async function handleVideoUpload(e) {
    const file = e.target.files[0];
    if (!file) return;

    const formData = new FormData();
    formData.append("video", file);

    showToast("Uploading video...", "info");
    try {
        const res = await fetch("/api/upload", { method: "POST", body: formData });
        const data = await res.json();
        if (data.success) {
            document.getElementById("source-select").value = "upload";
            document.getElementById("source-badge").textContent = `SOURCE: ${data.filename}`;
            showToast(data.message, "success");
            retryStream();
        } else {
            showToast(data.message, "danger");
        }
    } catch (err) {
        showToast(`Upload failed: ${err.message}`, "danger");
    }
}

// Trigger Emergency Simulation
async function triggerEmergencySimulation(approach) {
    try {
        const res = await fetch("/api/emergency/trigger", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ approach, vehicle_type: "ambulance" })
        });
        const data = await res.json();
        showToast(data.message, "danger");
    } catch (err) {
        showToast(`Emergency trigger error: ${err.message}`, "danger");
    }
}

// ---------------------------------------------------------------------------
// 6. Settings Modal Configuration
// ---------------------------------------------------------------------------
async function fetchConfig() {
    try {
        const res = await fetch("/api/config");
        if (!res.ok) return;
        const cfg = await res.json();

        document.getElementById("setting-min-green").value = cfg.min_green || 8;
        document.getElementById("setting-max-green").value = cfg.max_green || 45;
        document.getElementById("setting-yellow").value = cfg.yellow_duration || 3.0;
        document.getElementById("setting-all-red").value = cfg.all_red_duration || 2.0;
        document.getElementById("setting-weight-q").value = cfg.weight_queue || 1.8;
        document.getElementById("setting-weight-w").value = cfg.weight_wait || 0.25;
        document.getElementById("setting-cong-low").value = cfg.congestion_low_max || 3;
        document.getElementById("setting-cong-med").value = cfg.congestion_med_max || 7;
        document.getElementById("setting-confidence").value = cfg.confidence_threshold || 0.35;
    } catch (err) {
        console.error("Config fetch error:", err);
    }
}

async function handleSaveSettings(e) {
    e.preventDefault();
    const payload = {
        min_green: parseFloat(document.getElementById("setting-min-green").value),
        max_green: parseFloat(document.getElementById("setting-max-green").value),
        yellow_duration: parseFloat(document.getElementById("setting-yellow").value),
        all_red_duration: parseFloat(document.getElementById("setting-all-red").value),
        weight_queue: parseFloat(document.getElementById("setting-weight-q").value),
        weight_wait: parseFloat(document.getElementById("setting-weight-w").value),
        congestion_low_max: parseInt(document.getElementById("setting-cong-low").value),
        congestion_med_max: parseInt(document.getElementById("setting-cong-med").value),
        confidence_threshold: parseFloat(document.getElementById("setting-confidence").value)
    };

    try {
        const res = await fetch("/api/config", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload)
        });
        const data = await res.json();
        document.getElementById("settings-modal").style.display = "none";
        showToast(data.message || "Settings updated successfully!", "success");
    } catch (err) {
        showToast(`Save failed: ${err.message}`, "danger");
    }
}

async function updateConfigSetting(partial) {
    try {
        await fetch("/api/config", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(partial)
        });
    } catch (err) {
        console.error("Partial config update failed:", err);
    }
}

// ---------------------------------------------------------------------------
// 7. Video Stream Handling & Toast Alerts
// ---------------------------------------------------------------------------
function handleStreamError(imgEl) {
    document.getElementById("video-fallback").style.display = "block";
    imgEl.style.display = "none";
}

function retryStream() {
    const stream = document.getElementById("traffic-stream");
    const fallback = document.getElementById("video-fallback");
    fallback.style.display = "none";
    stream.style.display = "block";
    stream.src = `/video_feed?t=${Date.now()}`;
}

function showToast(message, type = "info") {
    const container = document.getElementById("toast-container");
    const toast = document.createElement("div");
    toast.className = `toast ${type}`;
    
    let icon = "fa-circle-info";
    if (type === "success") icon = "fa-circle-check";
    else if (type === "danger") icon = "fa-triangle-exclamation";

    toast.innerHTML = `<i class="fa-solid ${icon}"></i> <span>${message}</span>`;
    container.appendChild(toast);

    setTimeout(() => {
        toast.style.opacity = "0";
        setTimeout(() => toast.remove(), 300);
    }, 3500);
}
