"use strict";

const importFormat = document.getElementById("import-format");
const importFile = document.getElementById("video-file");
const importButton = document.getElementById("video-analyze");
const importStatus = document.getElementById("import-status");
const importProgress = document.getElementById("import-progress");
const fileLabel = document.getElementById("import-file-label");
let importing = false;
const formats = {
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
      if (request.status === 413) return reject(Error("檔案超過上傳限制，請縮小檔案。"));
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
  for (const control of document.querySelectorAll("#lookup input, #lookup select, #lookup button, #matches button, #ask button, #ask input, #examples button")) control.disabled = importing;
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

  const file = importFile.files[0];
  if (file.size === 0 || file.size > 2097152) {
    importProgress.hidden = true;
    importStatus.textContent = "請選擇非空白檔案。CSV、JSON 上限 2 MiB。";
    return;
  }
  importing = true;
  updateImportControls();
  videoScene.pause();
  importProgress.hidden = false;
  importProgress.value = 0;
  importStatus.textContent = "正在讀取場景資料…";
  try {
    const path = formats[importFormat.value][3];
    let report = await upload(path, file);
    if (report.status !== "ready" || !report.scene_id) throw Error(report.error || "無法取得路口資料。");
    importProgress.value = 100;
    importStatus.textContent = "已載入車流，請在路口即時畫面查看。";
    message.textContent = "";
    matches.replaceChildren();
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

const message = document.getElementById("lookup-message");
const matches = document.getElementById("matches");

async function junction(body, endpoint = "/api/junction") {
  const response = await fetch(endpoint, {
    method: "POST", headers: {"Content-Type":"application/json", "X-Video-View":"scene"},
    body: JSON.stringify(body)
  });
  const result = await response.json();
  if (!response.ok) throw Error(result.error || "搜尋失敗，請重新整理頁面。");
  return result;
}

function locate() {
  return new Promise((resolve, reject) => {
    const fail = () => reject(Error("無法定位，請允許位置權限或輸入縣市與兩條路名。"));
    if (!navigator.geolocation) return fail();
    navigator.geolocation.getCurrentPosition(({coords}) => {
      resolve([coords.latitude, coords.longitude].map(v => Number(v.toFixed(3))));
    }, fail, {timeout:10000, enableHighAccuracy:true});
  });
}

async function analyze(row) {
  videoScene.pause();
  const name = row.name + "（" + row.lat + ", " + row.lon + "）";
  message.textContent = name + "｜查詢交通偵測器並建立路網…";
  const scene = await junction({action:"select", node:row.node});
  message.textContent = scene.note + " 正在訓練 Q-learning 並比較固定時制…";
  await videoScene.open(scene.scene_id, name + " " + scene.source, scene.note);
  message.textContent = name + "｜" + scene.source + "｜" + scene.note;
}

async function runLookup(task) {
  if (importing) return;
  importing = true;
  importStatus.textContent = "";
  importProgress.hidden = true;
  updateImportControls();
  try {
    await task();
  } catch (err) {
    message.textContent = err.message;
  } finally {
    importing = false;
    updateImportControls();
  }
}

document.getElementById("lookup").addEventListener("submit", event => {
  event.preventDefault();
  runLookup(() => searchRoads(document.getElementById("roads").value.trim()));
});

async function searchRoads(query, after = null) {
    async function select(row) {
      await analyze(row);
      if (after) await after();
    }
    matches.replaceChildren();
    const mode = document.getElementById("location").value;
    const body = {query};
    if (!/^[一-鿿]{2,3}[市縣]/.test(query)) {
      if (mode === "city") throw Error("請輸入縣市及兩條路名，例如臺中市南區 興大路與學府路。");
      message.textContent = "正在定位…";
      if (mode === "host") body.host = true;
      else body.position = await locate();
    }
    message.textContent = "正在查詢道路交會點…";
    const {results} = await junction(body);
    if (results.length === 1) return select(results[0]);
    message.textContent = results.length ? "請選擇要模擬的路口。" : "找不到符合的雙向路口，請檢查路名或改用其他路口。";
    for (const row of results) {
      const choice = document.createElement("button");
      choice.textContent = row.name + (row.distance == null ? "" : " · 約 " + row.distance + " 公尺") + "（" + row.lat + ", " + row.lon + "）";
      choice.onclick = () => runLookup(() => select(row));
      matches.append(choice);
    }
}

const dialog = document.getElementById("dialog");
const question = document.getElementById("question");

function say(text, kind = "") {
  const line = document.createElement("p");
  line.className = kind;
  line.textContent = text;
  dialog.append(line);
  dialog.scrollTop = dialog.scrollHeight;
  return line;
}

async function reviewResults(text, model) {
  const metrics = videoScene.metrics();
  if (!metrics) throw Error("請先搜尋路口或試跑棒球場散場。");
  const {agent, baseline, vehicles, percent, manual} = metrics;
  if (agent?.mean_wait_s == null || baseline?.mean_wait_s == null) {
    say("本輪缺少可比較的平均停等資料，請查看下方通行比較。");
    return;
  }
  const label = metrics.baseline_type === "fixed" ? "固定時制" : "推估時序";
  const difference = Number((agent.mean_wait_s - baseline.mean_wait_s).toFixed(2));
  const trend = difference === 0 ? "兩者相同" :
    "每輛" + (difference < 0 ? "少等 " : "多等 ") + Math.abs(difference).toFixed(2) + " 秒";
  const lines = [
    "原始車流的 " + percent + "%，共 " + vehicles + " 輛。",
    "平均停等｜Q-learning " + agent.mean_wait_s.toFixed(2) + " 秒，" +
      label + " " + baseline.mean_wait_s.toFixed(2) + " 秒，" + trend + "。",
    "完成通行｜Q-learning " + agent.arrived + " 輛，" + label + " " + baseline.arrived + " 輛。"
  ];
  if (manual?.mean_wait_s != null) lines.push("手動操作後平均停等 " + manual.mean_wait_s.toFixed(2) + " 秒。");
  if (agent.over_60_count != null) lines.push("Q-learning 連續停等超過 60 秒的車輛有 " + agent.over_60_count + " 輛。");
  if (agent.arrived < vehicles || baseline.arrived < vehicles) lines.push("有車輛尚未完成，平均值只含已通行車輛。");
  else if (difference > 0) lines.push("這次固定或推估時序較快。建議降低車流再測試，檢查結果是否隨負載改變。");
  else if (agent.over_60_count > baseline.over_60_count && baseline.over_60_count != null)
    lines.push("平均等待雖未增加，但久候車輛變多，建議檢查各入口排隊。");
  say(lines.join("\n"));
  if (model) {
    const result = await junction({text, metrics}, "/api/assistant");
    if (result.comment) say("模型解讀｜" + result.comment);
  }
}

async function ask(text) {
  if (!text || importing) return;
  say(text, "request");
  question.value = "";
  const progress = say("正在解析任務…");
  await runLookup(async () => {
    try {
      const plan = await junction({text, current:videoScene.metrics()}, "/api/assistant");
      document.getElementById("model-name").textContent = plan.model || "內建指令模式 · Ollama 未回應或格式不符";
      const finish = async () => {
        progress.textContent = "正在解讀模擬結果…";
        await reviewResults(text, plan.model);
        progress.textContent = "分析完成";
      };
      matches.replaceChildren();
      if (plan.tool === "search") {
        document.getElementById("roads").value = plan.roads;
        progress.textContent = "正在搜尋路口，請查看下方搜尋區。";
        await searchRoads(plan.roads, finish);
        if (progress.textContent !== "分析完成") progress.textContent = message.textContent;
        return;
      }
      if (plan.tool === "clarify") {
        progress.textContent = "請指定一個路口、棒球場範例、車流增減百分比，或詢問本輪結果。";
        return;
      }
      if (plan.tool === "stadium") {
        progress.textContent = "正在模擬棒球場散場車流與行人…";
        message.textContent = "";
        const scene = await junction({action:"stadium"});
        await videoScene.open(scene.scene_id, "棒球場散場", "棒球場 JSON 模擬情境");
      } else if (plan.tool === "scale") {
        progress.textContent = "正在以原始車流的 " + plan.percent + "% 重跑兩組方案…";
        message.textContent = "";
        await videoScene.rescale(plan.percent);
      }
      await finish();
    } catch (error) {
      progress.textContent = error.message;
    }
  });
}

document.getElementById("ask").onsubmit = event => {
  event.preventDefault();
  ask(question.value.trim());
};
for (const button of document.querySelectorAll("#examples button")) {
  button.onclick = () => ask(button.textContent);
}
