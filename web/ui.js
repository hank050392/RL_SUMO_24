"use strict";

const importFormat = document.getElementById("import-format");
const importFile = document.getElementById("video-file");
const importButton = document.getElementById("video-analyze");
const importStatus = document.getElementById("import-status");
const importProgress = document.getElementById("import-progress");
const fileLabel = document.getElementById("import-file-label");
let importing = false;
const sharing = document.body.dataset.sharing === "true";

const formats = {
  video: ["video/mp4,.mp4", sharing ? "固定視角路口影片（MP4，最多 95 MB）" : "選擇固定視角的路口 MP4 影片", "分析影片並生成路網", "/api/video"],
  csv: [".csv,text/csv", "CSV 車流資料（最多 2 MiB）", "匯入 CSV 並規劃時序", "/api/traffic-csv"],
  json: [".json,application/json", "JSON 路口場景（最多 2 MiB）", "匯入 JSON 並規劃時序", "/api/traffic-json"],
};

function upload(path, file) {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open("POST", path);
    request.setRequestHeader("X-Video-View", "scene");
    request.responseType = "json";
    request.upload.onprogress = event => {
      if (!event.lengthComputable) return;
      const percent = Math.floor(100 * event.loaded / event.total);
      importProgress.value = percent;
      importStatus.textContent = "上傳中 " + percent + "%";
    };
    request.onerror = () => reject(Error("連線中斷，請確認分享服務仍在運作。"));
    request.onload = () => {
      if (request.status === 413) return reject(Error("檔案超過上傳限制，請縮短影片或壓縮檔案。"));
      if (!request.response || request.status >= 400) {
        reject(Error(request.response?.error || "上傳失敗，請重新整理頁面。"));
      } else {
        resolve(request.response);
      }
    };
    request.send(file);
  });
}

function updateImportControls() {
  [importFile.accept, fileLabel.textContent, importButton.textContent] = formats[importFormat.value];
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
  const isVideo = importFormat.value === "video";
  const file = importFile.files[0];
  if (file.size === 0 || (isVideo ? sharing && file.size > 95000000 : file.size > 2097152)) {
    importProgress.hidden = true;
    importStatus.textContent = "請選擇非空白檔案。MP4 上限 95 MB，CSV、JSON 上限 2 MiB。";
    return;
  }
  importing = true;
  updateImportControls();
  videoScene.pause();
  importProgress.hidden = !isVideo;
  importProgress.value = 0;
  importStatus.textContent = isVideo ? "正在上傳影片…" : "正在讀取場景資料…";
  try {
    const path = formats[importFormat.value][3];
    let report = await upload(path, file);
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
