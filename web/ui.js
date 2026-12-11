"use strict";

const importFormat = document.getElementById("import-format");
const importFile = document.getElementById("video-file");
const importButton = document.getElementById("video-analyze");
const importStatus = document.getElementById("import-status");
const importProgress = document.getElementById("import-progress");
const fileLabel = document.getElementById("import-file-label");
let importing = false;

function updateImportControls() {
  const csv = importFormat.value === "csv";
  importFile.accept = csv ? ".csv,text/csv" : "video/mp4,.mp4";
  fileLabel.textContent = csv ? "選擇 CSV 車流資料" : "選擇固定視角的路口 MP4 影片";
  importButton.textContent = csv ? "匯入 CSV 並規劃時序" : "分析影片並生成路網";
  importFormat.disabled = importing;
  importFile.disabled = importing;
  importButton.disabled = importing || !importFile.files.length;
}

importFormat.addEventListener("change", () => {
  importFile.value = "";
  importStatus.textContent = "";
  importProgress.hidden = true;
  updateImportControls();
});
importFile.addEventListener("change", updateImportControls);
importButton.addEventListener("click", async () => {
  if (importing || !importFile.files.length) return;
  const csv = importFormat.value === "csv";
  const file = importFile.files[0];
  importing = true;
  updateImportControls();
  videoScene.pause();
  importProgress.hidden = csv;
  importProgress.value = 0;
  importStatus.textContent = csv ? "正在讀取車流資料…" : "正在分析影片…";
  try {
    const path = csv ? "/api/traffic-csv" : "/api/video";
    const response = await fetch(path, {method: "POST", body: file,
      headers: {"X-Video-View": "scene"}});
    let report = await response.json();
    if (!response.ok) throw Error(report.error);
    while (report.status === "analyzing") {
      importProgress.value = report.progress;
      importStatus.textContent = `影片分析中 ${report.progress}%`;
      await new Promise(resolve => setTimeout(resolve, 900));
      const next = await fetch("/api/video");
      if (!next.ok) throw Error("無法讀取影片分析進度。");
      report = await next.json();
    }
    if (report.status !== "ready" || !report.scene_id) throw Error(report.error || "無法取得路口資料。");
    importProgress.value = 100;
    importStatus.textContent = "已載入車流，請在路口即時畫面查看。";
    await videoScene.open(report.scene_id, file.name);
  } catch (error) {
    importProgress.hidden = true;
    importStatus.textContent = error.message;
  } finally {
    importing = false;
    updateImportControls();
  }
});

updateImportControls();
