/**
 * script.js - Companion Script & Image Processing Controller
 * Handles image upload, static inference visualization, and modal display.
 */

document.addEventListener("DOMContentLoaded", () => {
    setupImageUploadHandlers();
});

function setupImageUploadHandlers() {
    const imgInput = document.getElementById("image-file-input");
    const btnTrigger = document.getElementById("btn-upload-image-trigger");
    const imgModal = document.getElementById("image-modal");
    const btnClose = document.getElementById("btn-close-image-modal");
    const btnCloseFooter = document.getElementById("btn-close-image-modal-footer");

    if (btnTrigger && imgInput) {
        btnTrigger.addEventListener("click", () => imgInput.click());
        imgInput.addEventListener("change", handleImageUpload);
    }

    if (btnClose && imgModal) {
        btnClose.addEventListener("click", () => { imgModal.style.display = "none"; });
    }
    if (btnCloseFooter && imgModal) {
        btnCloseFooter.addEventListener("click", () => { imgModal.style.display = "none"; });
    }
}

async function handleImageUpload(e) {
    const file = e.target.files[0];
    if (!file) return;

    const formData = new FormData();
    formData.append("image", file);

    if (typeof showToast === "function") {
        showToast("Processing static image with YOLOv8...", "info");
    }

    try {
        const res = await fetch("/api/process_image", {
            method: "POST",
            body: formData
        });
        const data = await res.json();

        if (data.success && data.result) {
            displayImageResults(data.result);
            if (typeof showToast === "function") {
                showToast(`Detection complete! Found ${data.result.total_detected} vehicles.`, "success");
            }
        } else {
            if (typeof showToast === "function") {
                showToast(data.message || "Failed to process image.", "danger");
            }
        }
    } catch (err) {
        console.error("Image processing error:", err);
        if (typeof showToast === "function") {
            showToast(`Error: ${err.message}`, "danger");
        }
    } finally {
        e.target.value = ""; // Reset file input
    }
}

function displayImageResults(result) {
    const imgModal = document.getElementById("image-modal");
    const imgPreview = document.getElementById("image-result-preview");
    const kpiTotal = document.getElementById("image-kpi-total");
    const kpiCongestion = document.getElementById("image-kpi-congestion");
    const approachStats = document.getElementById("image-approach-stats");
    const classStats = document.getElementById("image-class-stats");

    if (!imgModal) return;

    if (result.annotated_image_base64) {
        imgPreview.src = result.annotated_image_base64;
    }

    if (kpiTotal) kpiTotal.textContent = result.total_detected || 0;
    if (kpiCongestion) {
        kpiCongestion.textContent = result.congestion_level || "Low";
        if (result.congestion_level === "High") kpiCongestion.style.color = "#ef476f";
        else if (result.congestion_level === "Medium") kpiCongestion.style.color = "#ffd166";
        else kpiCongestion.style.color = "#06d6a0";
    }

    if (approachStats && result.counts_by_approach) {
        let html = "";
        for (const [app, count] of Object.entries(result.counts_by_approach)) {
            html += `<div>&bull; ${app.toUpperCase()}: <strong>${count}</strong></div>`;
        }
        approachStats.innerHTML = html;
    }

    if (classStats && result.counts_by_class) {
        let html = "";
        for (const [cls, count] of Object.entries(result.counts_by_class)) {
            if (count > 0) {
                html += `<div>&bull; ${cls.charAt(0).toUpperCase() + cls.slice(1)}: <strong>${count}</strong></div>`;
            }
        }
        classStats.innerHTML = html || "<div>None detected</div>";
    }

    imgModal.style.display = "flex";
}
