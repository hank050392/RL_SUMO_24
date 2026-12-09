"use strict";
const el = (id) => document.getElementById(id);
const modes = {signal: "Agent 建議", manual: "手動指揮"};
const phaseNames = ["南北向放行", "東西向放行", "行人專用"];
const phaseShort = ["南北", "東西", "行人"];
const directions = ["北 · 崇德路", "東 · 崇德十九路", "南 · 崇德路", "西 · 球場側"];
const scenarioNames = {release: "模擬散場 · 車流波峰與人流為假設", game: "2019/07/13 17:45–18:45 車流實測 · 到達時刻與人流為假設", day: "2019/07/13 11:00–12:00 車流實測 · 到達時刻與人流為假設"};
const policyNames = {fixed: "固定時制", queue: "排隊規則", event: "活動規則", dqn: "DQN", dqn_pedestrian: "DQN 行人優先", ppo: "PPO"};
let state, mode = "signal", playing = false, locked = false, timer;
let results, agentResults, frame = 0, playback = null;
let playRun = 0, recoveryAttempts = 0;
let recoveryReason = "";
let importSource = "video";
const canvas = el("map");
const mapContext = canvas.getContext("2d");
const roadLayer = document.createElement("canvas");
let roadLayerKey = "";

function stamp(second) {
  return String(Math.floor(second / 60)).padStart(2, "0") + ":" + String(second % 60).padStart(2, "0");
}

function render() {
  if (!state) return;
  const imported = state.scenario === "video";
  const sourceName = state.clearance_result?.source === "video" ? "影片" : "CSV";
  el("subtitle").textContent = imported ? `車流取自匯入${sourceName} · 使用 C04 四向路網 · 未加入行人流`
    : scenarioNames[state.scenario];
  el("location-crumb").textContent = imported ? `${sourceName} 車流 ／ SUMO` : "臺中洲際棒球場 ／ C04";
  el("location-title").textContent = imported ? `${sourceName} 車流模擬` : "崇德路 × 崇德十九路";
  el("west-label").textContent = imported ? "西側排隊" : "球場側排隊";
  el("goal-venue").textContent = imported ? "優先疏散西側" : "優先疏散球場側";
  const metrics = [["queue", state.queues.reduce((a, b) => a + b), "輛"], ["west", state.queues[3], "輛"],
    ["peds", state.ped_queues.reduce((a, b) => a + b), "人"], ["passed", state.results.arrived_cars, "輛"]];
  for (const [id, number, unit] of metrics) {
    const suffix = document.createElement("small");
    suffix.textContent = unit;
    el(id).replaceChildren(String(number), suffix);
  }
  el("progress").max = state.horizon;
  if (!playback) renderMapStatus(state);
  el("scenario").disabled = locked;
  el("reset").disabled = locked;
  const advice = state.advice;
  const agentActive = mode === "signal" && state.advisor === "agent";
  el("mission").hidden = !agentActive;
  el("agent-review").hidden = !agentActive;
  renderClearanceResult(state.clearance_result);
  el("goal").disabled = locked || playing || state.done;
  el("goal-clearance").hidden = !imported;
  el("goal").value = state.goal;
  if (agentActive) renderAgent(advice?.plan, state.feedback);
  const cleared = state.results.clearance_s !== null;
  el("policy").textContent = !advice ? "回合結束" : mode === "manual" ? "手動參考" : advice.source;
  el("advice-title").textContent = advice ? advice.title : cleared ? "本輪已完全清空" : "本輪已達時限";
  el("advice-text").textContent = advice ? advice.note
    : `剩餘 ${state.results.unfinished_cars} 輛車、${state.results.unfinished_pedestrians} 位行人。車輛平均停止 ${state.results.vehicle_stop_s.toFixed(1)} 秒，行人平均停止 ${state.results.pedestrian_stop_s.toFixed(1)} 秒。`;
  el("score").textContent = advice && !advice.plan?.clearance ? advice.scores.map((score, i) =>
    `${phaseShort[i]} ${state.allowed.includes(i) ? score.toFixed(1) + (advice.score_unit ?? "") : "暫不可選"}`).join("  ／  ") : "";
  el("manual-choices").hidden = mode !== "manual";
  for (const name of Object.keys(modes)) el(name).classList.toggle("selected", name === mode);
  document.querySelectorAll("[data-phase]").forEach(button => {
    const phase = Number(button.dataset.phase);
    button.textContent = (imported ? ["南北向", "東西向", "行人"] : ["崇德路", "崇德十九路", "行人"])[phase];
    button.disabled = locked || !state.allowed.includes(phase) || state.done || playing;
  });
  for (const id of ["adopt", "hold", "signal", "manual"]) el(id).disabled = locked || playing || state.done;
  el("play").disabled = state.done || (locked && !playing);
  el("play").textContent = state.done ? "本輪結束" : playing ? "Ⅱ 暫停"
    : agentActive ? "▶ 自動交管" : "▶ 自動展示";
  el("directions").replaceChildren(...directions.map((label, i) => {
    const row = document.createElement("div");
    row.className = "approach" + (i === 3 ? " west" : "");
    const name = document.createElement("span");
    name.textContent = imported ? ["北側", "東側", "南側", "西側"][i] : label;
    const bar = document.createElement("div");
    bar.className = "bar";
    const fill = document.createElement("i");
    fill.style.width = Math.min(100, 3.2 * state.queues[i]) + "%";
    bar.append(fill);
    const count = document.createElement("span");
    count.textContent = state.queues[i] + " 輛";
    row.append(name, bar, count);
    return row;
  }));
  const records = state.log.toReversed().map(record => {
    const row = document.createElement("tr");
    for (const value of [stamp(record.time), modes[record.mode], record.recommendation, record.executed, record.outcome]) {
      const cell = document.createElement("td");
      cell.textContent = value;
      row.append(cell);
    }
    return row;
  });
  if (!records.length) {
    const row = document.createElement("tr");
    const cell = document.createElement("td");
    cell.colSpan = 5;
    cell.className = "empty";
    cell.textContent = "採用或略過一次建議後，紀錄會顯示於此。";
    row.append(cell);
    records.push(row);
  }
  el("log").replaceChildren(...records);
}

class RequestError extends Error {
  constructor(message, recoverable) {
    super(message);
    this.recoverable = recoverable;
  }
}

async function request(path, payload) {
  const starting = path === "/api/start";
  const controller = starting ? null : new AbortController();
  const timeout = controller && setTimeout(() => controller.abort(), 6000);
  let response, body;
  try {
    response = await fetch(path, {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payload), signal: controller?.signal});
    body = await response.json();
  } catch {
    throw new RequestError(starting ? "無法取得啟動回覆，請確認執行 app.py 的終端機是否還開著。"
      : "未收到完整的模擬伺服器回覆。", !starting);
  } finally {
    clearTimeout(timeout);
  }
  if (!response.ok) {
    throw new RequestError(body.error || "模擬伺服器回傳錯誤。",
      response.status === 409 || response.status >= 500);
  }
  return body;
}

function pace() {
  return 1000 / Number(el("speed").value);
}

function playStatus(message) {
  const status = el("play-status");
  status.textContent = message;
  status.hidden = !message;
}

function stop(message = "") {
  playRun++;
  playing = false;
  clearTimeout(timer);
  playStatus(message);
  render();
}

async function refresh(path, payload) {
  if (locked) return;
  locked = true;
  el("error").textContent = "";
  if (!playing) render();
  try {
    const next = await request(path, payload);
    if ((path === "/api/step" || path === "/api/resume") && state && next.time > state.time) {
      const remaining = playback ? playback.start + playback.duration - performance.now() : 0;
      if (remaining > 0) await new Promise(resolve => setTimeout(resolve, remaining));
      const samples = [state, ...(next.motion ?? []), next];
      playback = {start: performance.now(), duration: pace() * Math.min(1, (next.time - state.time) / 5), samples,
        targets: samples.slice(1).map(sample => ({
          cars: new Map(sample.cars.map(car => [car[0], car])),
          people: new Map(sample.people.map(person => [person[0], person]))
        }))};
    } else if (path === "/api/start") playback = null;
    state = next;
    if (next.done) {
      stop(next.results.clearance_s !== null
        ? "本輪結束：車輛與行人已清空。按「重設」可開始新一輪。"
        : "本輪結束：達到模擬時間上限。按「重設」可開始新一輪。");
    }
    return true;
  } catch (error) {
    if (playing && error.recoverable && recoveryAttempts < 3) {
      recoveryAttempts++;
      recoveryReason = error.message;
      playStatus(`模擬進度同步中（${recoveryAttempts}/3）。${recoveryReason}`);
    } else if (playing) {
      stop(`自動交管暫停：${error.message}`);
    } else {
      el("error").textContent = error.message;
    }
    return false;
  } finally {
    locked = false;
    render();
    scheduleDraw();
  }
}

async function reset() {
  if (locked) return;
  stop();
  const scenario = el("scenario").value;
  const goal = scenario === "video" && state?.scenario !== "video" ? "clearance" :
    (scenario !== "video" && el("goal").value === "clearance" ? "balanced" : el("goal").value);
  await refresh("/api/start", {mode, scenario, advisor: "agent", goal,
    seed: 981, import_source: importSource});
}

async function step(command, target) {
  if (!state || locked || state.done) return;
  return refresh("/api/step", {mode, session: state.session, time: state.time, command, target,
    advisor: state.advisor, goal: state.goal, animate: true,
    camera_sequence: state.advice?.plan?.camera?.sequence});
}

async function loop(run) {
  if (!playing || run !== playRun) return;
  let advanced = false;
  if (recoveryAttempts) {
    const time = state.time;
    const synced = await refresh("/api/resume", {mode, session: state.session, time});
    if (!playing || run !== playRun) return;
    if (!synced) {
      timer = setTimeout(() => loop(run), 250);
      return;
    }
    advanced = state.time > time;
  }
  if (!advanced) advanced = await step("adopt");
  if (!playing || run !== playRun) return;
  if (advanced) {
    if (recoveryAttempts) playStatus(`已恢復播放。同步原因：${recoveryReason}`);
    recoveryAttempts = 0;
  }
  const lead = playback ? Math.min(100, playback.duration / 3) : 0;
  const delay = recoveryAttempts ? (recoveryAttempts === 1 ? 0 : 250)
    : playback ? playback.start + playback.duration - performance.now() - lead : pace();
  timer = setTimeout(() => loop(run), Math.max(0, delay));
}

function renderMapStatus(scene) {
  const phase = scene.stage === "green" ? phaseNames[scene.green]
    : scene.stage === "yellow" ? "黃燈過渡" : "全紅／清空";
  const clock = stamp(scene.time);
  if (el("phase").textContent !== phase) {
    el("phase").textContent = phase;
    el("phase").classList.toggle("transit", scene.stage !== "green");
  }
  if (el("clock").textContent !== clock) {
    el("clock").textContent = clock;
    el("progress").value = scene.time;
  }
}

function scheduleDraw() {
  if (frame) cancelAnimationFrame(frame);
  frame = requestAnimationFrame(draw);
}

function draw(now) {
  frame = 0;
  const width = canvas.clientWidth, height = canvas.clientHeight;
  if (!width || !height) return;
  const dpi = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(width * dpi) || canvas.height !== Math.round(height * dpi)) {
    canvas.width = Math.round(width * dpi); canvas.height = Math.round(height * dpi);
  }
  let ctx = mapContext;
  ctx.setTransform(dpi, 0, 0, dpi, 0, 0);
  const cx = width / 2, cy = height / 2;
  const scale = Math.min(width / 125, height / 112, 3.9);

  function rect(x, y, w, h, color, radius = 0) {
    ctx.fillStyle = color;
    if (!radius) ctx.fillRect(x, y, w, h);
    else {
      ctx.beginPath();
      ctx.roundRect(x, y, w, h, radius);
      ctx.fill();
    }
  }

  function line(x1, y1, x2, y2, color, thickness, dash = []) {
    ctx.strokeStyle = color;
    ctx.lineWidth = thickness;
    ctx.setLineDash(dash);
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  function dot(x, y, radius, color) {
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
  }

  function label(text, x, y, color = "#c2d3e2") {
    ctx.font = "650 12px system-ui";
    ctx.textAlign = "center";
    const w = ctx.measureText(text).width;
    rect(x - w / 2 - 9, y - 14, w + 18, 22, "#101e2bed", 6);
    ctx.fillStyle = color;
    ctx.fillText(text, x, y + 1);
  }

  if (!state) return;
  const progress = playback
    ? Math.min(playback.targets.length, Math.max(0, (now - playback.start) / playback.duration) * playback.targets.length)
    : 0;
  const index = Math.floor(progress), alpha = progress - index;
  const scene = playback?.samples[index] ?? state;
  renderMapStatus(scene);
  const targets = playback?.targets[index];
  const layerKey = [width, height, dpi, scene.stage, scene.green, state.scenario].join("/");
  if (roadLayerKey !== layerKey) {
    roadLayerKey = layerKey;
    roadLayer.width = canvas.width;
    roadLayer.height = canvas.height;
    ctx = roadLayer.getContext("2d");
    ctx.setTransform(dpi, 0, 0, dpi, 0, 0);
    const backdrop = ctx.createLinearGradient(0, 0, width, height);
    backdrop.addColorStop(0, "#173c39");
    backdrop.addColorStop(1, "#182633");
    rect(0, 0, width, height, backdrop);

    const approaches = state.map_approaches;
    const roadReach = Math.max(width, height) / scale;
    const verticalHalf = approaches[0].crossing_span / 2;
    const horizontalHalf = approaches[1].crossing_span / 2;
    const asphalt = "#263544";
    const cornerX = (verticalHalf + 2.4) * scale + 11;
    const cornerY = (horizontalHalf + 2.4) * scale + 11;
    for (const left of [true, false]) {
      for (const top of [true, false]) {
        const x = left ? 11 : cx + cornerX;
        const y = top ? 11 : cy + cornerY;
        const w = cx - cornerX - 11, h = cy - cornerY - 11;
        if (w > 0 && h > 0) rect(x, y, w, h, "#b3d5e209", 13);
      }
    }
    ctx.save();
    ctx.translate(cx, cy);
    ctx.scale(scale, scale);
    rect(-verticalHalf - 2.4, -roadReach, 2 * (verticalHalf + 2.4), 2 * roadReach, "#607684");
    rect(-roadReach, -horizontalHalf - 2.4, 2 * roadReach, 2 * (horizontalHalf + 2.4), "#607684");
    rect(-verticalHalf, -roadReach, 2 * verticalHalf, 2 * roadReach, asphalt);
    rect(-roadReach, -horizontalHalf, 2 * roadReach, 2 * horizontalHalf, asphalt);
    rect(-verticalHalf - 0.7, -horizontalHalf - 0.7, 2 * (verticalHalf + 0.7),
      2 * (horizontalHalf + 0.7), asphalt, 0.8);

    for (const [i, approach] of approaches.entries()) {
      const {lanes, stop, crossing, crossing_span: span, crossing_width: crossingWidth} = approach;
      const half = span / 2;
      const active = scene.green === i % 2;
      const green = active && scene.stage === "green";
      const tone = green ? "#66e6b4" : active && scene.stage === "yellow" ? "#ffd077" : "#fb7e88";
      ctx.save();
      ctx.rotate(i * Math.PI / 2);
      if (green) rect(-half, -roadReach, half, roadReach - stop, "#38c79a14");
      for (const x of [-half, half]) line(x, -roadReach, x, -stop, "#8199a7", 0.23);
      line(-0.21, -roadReach, -0.21, -stop - 0.6, "#d8b168", 0.18);
      line(0.21, -roadReach, 0.21, -stop - 0.6, "#d8b168", 0.18);
      let laneEdge = 0;
      for (const laneWidth of lanes.slice(0, -1)) {
        laneEdge += laneWidth;
        for (const x of [-laneEdge, laneEdge]) {
          line(x, -roadReach, x, -stop - 0.8, "#8ca0af", 0.15, [2.5, 3.2]);
        }
      }
      const stripes = Math.round(span / 1.4), stride = span / stripes;
      const pedestrianGreen = scene.green === 2 && scene.stage === "green";
      for (let stripe = 0; stripe < stripes; stripe++) {
        rect(-half + stripe * stride + stride * 0.23, -crossing - crossingWidth / 2 + 0.58,
          stride * 0.54, crossingWidth - 1.16, pedestrianGreen ? "#a2e9d6" : "#d9e5ec");
      }
      // The outer edge of the marking is the SUMO approach's lane endpoint.
      rect(-half, -stop, half, 0.37, "#f4f8fc");
      const signalX = -half - 2.45, signalY = -stop - 1.45;
      rect(signalX - 1.31, signalY - 1.31, 2.62, 2.62, "#0b1722", 0.65);
      dot(signalX, signalY, 0.78, tone);
      if (pedestrianGreen) dot(half + 1.1, -crossing, 0.65, "#a2e9d6");
      ctx.restore();
    }
    ctx.restore();

    if (state.scenario === "video") {
      label("東西向", width - 65, cy + horizontalHalf * scale + 27);
      label("南北向", cx + verticalHalf * scale + 45, height - 29);
    } else if (width >= 480) {
      label("← 洲際球場方向", Math.max(76, cx * 0.47), cy - horizontalHalf * scale - 32, "#a9e8cf");
      label("崇德十九路", width - 66, cy + horizontalHalf * scale + 27);
    }
    if (state.scenario !== "video") label("崇德路三段", cx + verticalHalf * scale + 56, height - 29);

    ctx = mapContext;
  }
  ctx.drawImage(roadLayer, 0, 0, width, height);

  for (const [id, x, y, angle, waiting, length, carWidth] of scene.cars) {
    const next = targets?.cars.get(id);
    const turn = next ? (next[3] - angle + 540) % 360 - 180 : 0;
    // Snap across teleports. For normal motion, interpolate only adjacent SUMO seconds.
    const smooth = next && Math.abs(turn) <= 45 && Math.hypot(next[1] - x, next[2] - y) <= 18;
    const px = cx + (smooth ? x + (next[1] - x) * alpha : x) * scale;
    const py = cy - (smooth ? y + (next[2] - y) * alpha : y) * scale;
    if (px < -24 || py < -24 || px > width + 24 || py > height + 24) continue;
    ctx.save();
    ctx.translate(px, py);
    ctx.rotate((angle + (smooth ? turn * alpha : 0)) * Math.PI / 180);
    ctx.scale(scale, scale);
    // SUMO supplies the front bumper. The body extends towards the rear (+y).
    rect(-carWidth / 2, 0, carWidth, length, waiting ? "#ffb773" : "#7cc6ff", 0.36);
    rect(-carWidth * 0.35, length * 0.23, carWidth * 0.7, length * 0.24, "#24475e", 0.15);
    rect(-carWidth * 0.35, length * 0.71, carWidth * 0.7, length * 0.13, "#34576c", 0.12);
    for (const side of [-1, 1]) {
      dot(side * carWidth * 0.29, length * 0.08, 0.14, "#eff8ff");
    }
    ctx.restore();
  }

  for (const [id, x, y] of scene.people) {
    const next = targets?.people.get(id);
    const px = cx + (next ? x + (next[1] - x) * alpha : x) * scale;
    const py = cy - (next ? y + (next[2] - y) * alpha : y) * scale;
    dot(px, py, 3.3, "#183b3a");
    dot(px, py, 2.25, "#a6ffe1");
  }
  if (targets) frame = requestAnimationFrame(draw);
  else playback = null;
}
function renderClearanceResult(result) {
  el("clearance-result").hidden = !result;
  if (!result) return;
  const {simulation_exits: exits, last_arrival: lastArrival, agent_only: agentOnly,
    vehicles, simulation_stop_s: simulationStop, offline_plan: offlinePlan, video_replay: replay} = result;
  const label = offlinePlan ? "採用預先規劃建議" : agentOnly ? "採用 Agent 建議" : "本次操作";
  const replayLabel = "影片推估時序的 SUMO 重播";
  const clearance = exits.length === vehicles ? exits.at(-1) : null;
  const showTime = seconds => seconds === null ? "—" : seconds.toFixed(1) + " 秒";
  function row(name, times, stopTime) {
    const last = times.length === vehicles ? times.at(-1) : null;
    return dataRow([name, `${times.length} / ${vehicles}`, showTime(last),
      showTime(last === null ? null : last - lastArrival), showTime(stopTime)]);
  }
  const rows = [row(label, exits, simulationStop)];
  if (replay) rows.unshift(row(replayLabel, replay.exits, replay.stop_s));
  el("clearance-rows").replaceChildren(...rows);
  el("clearance-legend").hidden = !replay;
  el("clearance-note").textContent = replay
    ? `重播採用車流推估的切燈時刻（第 ${replay.switches.join("、")} 秒）。第 ${replay.recovery_at} 秒起，剩餘車輛由排隊規則處理。`
    : "目前沒有足夠的車流過線證據建立影片時序重播。";
  const remaining = vehicles - exits.length;
  let summary = remaining === 0
    ? `${vehicles} 輛車已離開路口。`
    : `${state.done ? "已達模擬時間上限" : "模擬進行中"}，還有 ${remaining} 輛尚未離開路口。`;
  if (clearance !== null && replay?.exits.length === vehicles) {
    const gap = clearance - replay.exits.at(-1);
    summary = gap === 0 ? "兩組同時清空。"
      : `本次模擬比影片時序重播${gap < 0 ? "早" : "晚"} ${showTime(Math.abs(gap))}清空。`;
  } else if (replay && replay.exits.length !== vehicles) {
    summary += "影片時序重播在時限內未完成清空。";
  }
  el("clearance-summary").textContent = summary;
  drawClearanceChart();
}

function drawClearanceChart() {
  const result = state?.clearance_result;
  const plot = el("clearance-chart");
  if (!result || !plot.clientWidth) return;
  const {simulation_exits: exits, vehicles, video_replay: replay} = result;
  const width = plot.clientWidth, height = plot.clientHeight;
  const dpi = window.devicePixelRatio || 1;
  const pixelsWide = Math.round(width * dpi), pixelsHigh = Math.round(height * dpi);
  if (plot.width !== pixelsWide) plot.width = pixelsWide;
  if (plot.height !== pixelsHigh) plot.height = pixelsHigh;
  const chart = plot.getContext("2d");
  chart.setTransform(dpi, 0, 0, dpi, 0, 0);
  chart.clearRect(0, 0, width, height);
  const left = 36, right = width - 16, top = 22, bottom = height - 31;
  const maxTime = Math.max(10, Math.ceil(Math.max(state.time, replay?.exits.at(-1) ?? 0) / 10) * 10);
  const maxCount = Math.max(4, Math.ceil(vehicles / 4) * 4);
  const x = t => left + t / maxTime * (right - left);
  const y = n => bottom - n / maxCount * (bottom - top);
  chart.font = "11px system-ui";
  chart.fillStyle = "#a9bfd1";
  chart.fillText("輛", 9, 14);
  chart.strokeStyle = "#34475b";
  for (let i = 0; i <= 4; i++) {
    const n = i * maxCount / 4;
    chart.fillText(n, 6, y(n) + 4);
    chart.beginPath();
    chart.moveTo(left, y(n));
    chart.lineTo(right, y(n));
    chart.stroke();
    const t = Math.round(i * maxTime / 4);
    chart.fillText(t, Math.min(right - 12, x(t)), bottom + 17);
  }
  chart.fillText("秒", right - 10, height - 1);
  function drawExits(times, color, end) {
    chart.strokeStyle = color;
    chart.lineWidth = 2;
    chart.beginPath();
    chart.moveTo(left, bottom);
    times.forEach((time, i) => {
      chart.lineTo(x(time), y(i));
      chart.lineTo(x(time), y(i + 1));
    });
    chart.lineTo(x(end), y(times.length));
    chart.stroke();
  }
  if (replay) drawExits(replay.exits, "#ffbd7a", maxTime);
  drawExits(exits, "#65dbb2", state.time);
}

function dataRow(values) {
  const row = document.createElement("tr");
  for (const value of values) {
    const cell = document.createElement("td");
    cell.textContent = value;
    row.append(cell);
  }
  return row;
}

function renderAgent(plan, feedback) {
  el("candidate-table").hidden = Boolean(plan?.clearance);
  el("candidate-description").textContent = plan?.clearance ? plan.reason : "分數由路況、任務加權與模型推薦組成。";
  const rows = (plan?.candidates ?? []).map(candidate => {
    const row = dataRow([candidate.label, candidate.base.toFixed(1), candidate.task_bonus.toFixed(1), plan.camera ? candidate.camera_bonus.toFixed(1) : "—",
      candidate.votes.length ? candidate.votes.length + " 票" : "—", candidate.allowed ? candidate.score.toFixed(1) : "暫不可選"]);
    if (candidate.phase === plan.target) row.className = "chosen";
    return row;
  });
  el("candidate-rows").replaceChildren(...rows);
  el("tradeoff").textContent = plan?.tradeoff ?? "過渡期間由模擬器完成既定清空程序。";
  if (state.done) el("tradeoff").textContent = "本輪已結束。";
  el("feedback-summary").textContent = feedback
    ? `${stamp(feedback.before.time)} → ${stamp(feedback.after.time)} · ${feedback.goal_label} · ${feedback.outcome} · 請求 ${feedback.target}`
    : "採用或略過建議後，顯示執行結果。";
  const stageNames = {yellow: "黃燈過渡", clearance: "全紅／清空"};
  const westLabel = state.scenario === "video" ? "西側" : "球場側";
  el("feedback-values").textContent = feedback
    ? `${westLabel} ${feedback.before.west_queue} → ${feedback.after.west_queue} 輛，行人最久 ${feedback.before.pedestrian_wait} → ${feedback.after.pedestrian_wait} 秒。當前燈號為 ${stageNames[feedback.after.stage] ?? phaseNames[feedback.after.phase]}。`
    : "";
  let next = "";
  if (state.done) next = "本輪結束。";
  else if (feedback && plan && feedback.goal === plan.goal) {
    if (plan.evidence.stage !== "green") next = `重新觀察：${plan.reason}`;
    else {
      const previous = plan.candidates[feedback.recommended_phase].label;
      const current = plan.candidates[plan.target].label;
      const decision = previous === current ? `維持建議 ${current}` : `建議從 ${previous} 改為 ${current}`;
      next = `重新決策：${decision}。${plan.reason}`;
    }
  }
  el("feedback-next").textContent = next;
}

function renderResults() {
  const selection = results.filter(row => row.scenario === el("result-scenario").value);
  const format = (value, unit) => value === null ? "—" : Number(value).toFixed(1) + unit;
  const cells = selection.map(row => [policyNames[row.policy], format(row.vehicle_stop_s, " 秒"), format(row.pedestrian_stop_s, " 秒"),
    format(row.west_peak_queue, " 輛"), format(row.peak_pedestrian_wait_s, " 秒"), format(row.clearance_s, " 秒"), row.clearance_successes + " / " + row.replications]);
  el("results-table").replaceChildren(...cells.map(values => {
    const row = document.createElement("tr");
    for (const value of values) {
      const td = document.createElement("td");
      td.textContent = value;
      row.append(td);
    }
    return row;
  }));
  const metric = el("result-metric").value;
  const chartLabels = {
    vehicle_stop_s: "平均車輛停止時間（秒／輛）",
    pedestrian_stop_s: "平均行人停止時間（秒／人）",
    peak_pedestrian_wait_s: "每回合行人最久等待的平均（秒）",
    clearance_rate: "限時內完全清空率（%）"
  };
  const isRate = metric === "clearance_rate";
  const metricValue = row => isRate ? 100 * row.clearance_successes / row.replications : row[metric];
  const maximum = isRate ? 100 : Math.max(1, ...selection.map(metricValue)) * 1.1;
  const colors = {fixed: "#87a1c3", queue: "#c3a1f4", event: "#69d7b5", dqn: "#7cc6ff", dqn_pedestrian: "#ffd085", ppo: "#ff9da4"};
  const label = document.createElement("p");
  label.className = "chart-title";
  label.textContent = chartLabels[metric];
  el("chart").replaceChildren(label, ...selection.map(row => {
    const div = document.createElement("div");
    div.className = "chart-row";
    const name = document.createElement("span");
    const bar = document.createElement("div");
    const value = document.createElement("span");
    const fill = document.createElement("i");
    name.textContent = policyNames[row.policy];
    const amount = metricValue(row);
    value.textContent = format(amount, isRate ? "%" : " 秒");
    bar.className = "bar";
    fill.style.width = 100 * amount / maximum + "%";
    fill.style.setProperty("--chart-color", colors[row.policy]);
    bar.append(fill);
    div.append(name, bar, value);
    return div;
  }));
}
async function showResults() {
  if (playing) stop();
  el("live-view").hidden = true;
  el("results-view").hidden = false;
  el("scenario-tools").hidden = true;
  el("live-tab").classList.remove("active");
  el("results-tab").classList.add("active");
  try {
    if (!results) {
      const response = await fetch("/api/results");
      if (!response.ok) throw Error("找不到實驗結果。");
      results = await response.json();
    }
    el("status-msg").textContent = "";
    renderResults();
    if (!agentResults) {
      const response = await fetch("/api/agent-results");
      if (!response.ok) throw Error("找不到交管任務評估。");
      agentResults = await response.json();
    }
    const labels = {fixed: "固定時制", event: "活動規則", balanced: "人車均衡", venue: "優先疏散球場側", pedestrian: "優先降低行人等待"};
    el("agent-result-rows").replaceChildren(...agentResults.map(row => dataRow([
      labels[row.policy], row.west_peak_queue + " 輛", row.vehicle_stop_s + " 秒",
      row.pedestrian_stop_s + " 秒", row.peak_pedestrian_wait_s + " 秒", row.cleared + " / " + row.runs
    ])));
  } catch (error) {
    el("status-msg").textContent = error.message;
  }
}
el("live-tab").addEventListener("click", () => {
  el("results-view").hidden = true;
  el("live-view").hidden = false;
  el("scenario-tools").hidden = false;
  el("results-tab").classList.remove("active");
  el("live-tab").classList.add("active");
  scheduleDraw();
});
el("results-tab").addEventListener("click", showResults);
for (const id of ["result-scenario", "result-metric"]) {
  el(id).addEventListener("change", () => { if (results) renderResults(); });
}
el("reset").addEventListener("click", reset);
el("scenario").addEventListener("change", reset);
el("adopt").addEventListener("click", () => step("adopt"));
el("hold").addEventListener("click", () => step("hold"));
function togglePlayback() {
  if (playing) stop("已手動暫停。");
  else if (!locked && state && !state.done) {
    playing = true;
    recoveryAttempts = 0;
    playStatus("");
    render();
    loop(++playRun);
  }
}
el("play").addEventListener("click", togglePlayback);
for (const name of Object.keys(modes)) el(name).addEventListener("click", () => {
  if (mode !== name) {
    mode = name;
    render();
    if (state) updateTask();
  }
});
el("goal").addEventListener("change", () => updateTask(el("goal").value));
async function updateTask(goal = state?.goal) {
  if (!state || locked || state.done) return;
  await refresh("/api/mode", {mode, advisor: "agent", goal, session: state.session, time: state.time});
}
document.querySelectorAll("[data-phase]").forEach(button => button.addEventListener("click",
  () => step("manual", Number(button.dataset.phase))));
const cameraStates = {
  connecting: "連線中", warming: "累積連續影格中", calibration: "請框選單一來向的排隊區",
  no_detections: "觀測區未偵測到車輛，排隊狀況未知",
  offline: "影像暫時中斷", stale: "影格已過期", error: "影像分析失敗", ended: "影片播放完畢"
};
let calibrating = false;
let firstCorner = null;

async function monitorCamera() {
  try {
    const response = await fetch("/api/camera");
    if (!response.ok) throw Error("無法取得攝影機狀態");
    const camera = await response.json();
    if (camera.status === "disabled") return;
    el("camera-panel").hidden = false;
    el("camera-source").textContent = camera.kind === "replay" ? "C04 影片回放"
      : camera.camera_id === "TC00258" ? "TC00258 公益路 × 文心路" : "TC00264 即時觀測";
    el("camera-scope").textContent = camera.feeds_agent
      ? "東西向單一觀測區。其餘來向、行人與現場燈號未觀測。"
      : "公益路鏡頭用於辨識測試。洲際路口建議採用 SUMO 資料。";
    if (camera.preview && !calibrating) {
      el("camera-frame").src = "/api/camera/frame?t=" + Date.now();
      el("camera-frame").hidden = false;
    }
    el("camera-calibrate").disabled = !camera.preview || camera.status === "ended";
    if (!calibrating) {
      el("camera-status").textContent = camera.status === "ready"
        ? `觀測區辨識 ${camera.vehicles_detected} 輛 · 排隊估計 ${camera.queue} 輛 · 機車偵測 ${camera.motorcycles_detected} 輛，停等 ${camera.motorcycles_stopped} 輛`
        : cameraStates[camera.status] + "，目前以 SUMO 觀測提供建議。";
    }
    el("camera-detail").textContent = camera.observed_at
      ? "接收時間 " + new Date(camera.observed_at).toLocaleTimeString("zh-TW", {timeZone: "Asia/Taipei"}) : "";
    if (state && state.scenario !== "video" && !state.done && !playing && !locked && !calibrating && mode === "signal" &&
        !el("live-view").hidden) {
      const applied = state.advice?.plan?.camera?.sequence;
      if (applied !== (camera.status === "ready" && camera.feeds_agent ? camera.sequence : undefined)) {
        await updateTask();
      }
    }
  } catch (error) {
    if (!el("camera-panel").hidden) el("camera-status").textContent = error.message;
  }
  setTimeout(monitorCamera, 1600);
}

el("camera-calibrate").addEventListener("click", () => {
  calibrating = !calibrating;
  firstCorner = null;
  el("camera-frame").classList.toggle("calibrating", calibrating);
  el("camera-calibrate").textContent = calibrating ? "取消框選" : "調整觀測區";
  if (calibrating) el("camera-status").textContent = "點擊來車排隊區的第一個角。";
});
el("camera-frame").addEventListener("click", async event => {
  if (!calibrating || !state || locked || playing) return;
  const box = event.currentTarget.getBoundingClientRect();
  const point = [(event.clientX - box.left) / box.width, (event.clientY - box.top) / box.height];
  if (!firstCorner) {
    firstCorner = point;
    el("camera-status").textContent = "點擊排隊區的對角。";
    return;
  }
  const bounds = [...firstCorner, ...point];
  el("camera-calibrate").click();
  await refresh("/api/camera/region", {mode, session: state.session, time: state.time, bounds});
});
new ResizeObserver(scheduleDraw).observe(canvas);
new ResizeObserver(drawClearanceChart).observe(el("clearance-chart"));
reset();
monitorCamera();

const defaultVideoRegion = [.345, .25, .65, .735];
let videoURL, videoRegion, videoCorner, importing = false;
const videoPreview = el("video-preview");
const importFormat = el("import-format");
const importFile = el("video-file");

importFormat.addEventListener("change", () => {
  const csv = importFormat.value === "csv";
  importFile.value = "";
  importFile.accept = csv ? ".csv,text/csv" : "video/mp4,.mp4";
  el("import-file-label").textContent = csv ? "選擇車流 CSV" : "選擇固定視角的十字路口 MP4 影片";
  el("video-analyze").textContent = csv ? "匯入 CSV 並開始模擬" : "分析影片並開始模擬";
  el("csv-instruction").hidden = !csv;
  el("import-progress").hidden = true;
  importFile.dispatchEvent(new Event("change"));
});

function drawVideoRegion(region) {
  videoRegion = region;
  const [left, top, right, bottom] = region;
  const box = el("video-region");
  box.style.left = left * 100 + "%";
  box.style.top = top * 100 + "%";
  box.style.width = (right - left) * 100 + "%";
  box.style.height = (bottom - top) * 100 + "%";
  const margin = Number(el("entry-margin").value) / 100;
  const dx = (right - left) * margin, dy = (bottom - top) * margin;
  const entry = el("video-entry-region");
  entry.style.left = (left - dx) * 100 + "%";
  entry.style.top = (top - dy) * 100 + "%";
  entry.style.width = (right - left + 2 * dx) * 100 + "%";
  entry.style.height = (bottom - top + 2 * dy) * 100 + "%";
}
el("entry-margin").addEventListener("input", () => {
  if (videoRegion) drawVideoRegion(videoRegion);
});

importFile.addEventListener("change", () => {
  const file = importFile.files[0];
  const preview = file && importFormat.value === "video";
  if (videoURL) URL.revokeObjectURL(videoURL);
  videoCorner = null;
  el("video-analyze").disabled = !file;
  el("import-preview").hidden = !preview;
  el("import-instruction").hidden = !preview;
  el("entry-margin-label").hidden = !preview;
  el("import-status").textContent = preview ? "請確認綠框罩住中央路口。" : "";
  if (preview) {
    videoURL = URL.createObjectURL(file);
    videoPreview.src = videoURL;
    drawVideoRegion(defaultVideoRegion);
  } else {
    videoPreview.removeAttribute("src");
    videoPreview.load();
  }
});

videoPreview.addEventListener("error", () => {
  if (importFormat.value === "video" && importFile.files.length && !importing) {
    el("import-status").textContent = "瀏覽器無法預覽這個格式。建議使用 H.264 MP4，或用預設範圍分析。";
  }
});

el("import-preview").addEventListener("click", event => {
  if (importing || !videoPreview.videoWidth) return;
  const bounds = videoPreview.getBoundingClientRect();
  const point = [(event.clientX - bounds.left) / bounds.width, (event.clientY - bounds.top) / bounds.height];
  if (!videoCorner) {
    videoCorner = point;
    el("import-status").textContent = "再點中央路口的另一個角。";
    return;
  }
  const left = Math.min(videoCorner[0], point[0]), right = Math.max(videoCorner[0], point[0]);
  const top = Math.min(videoCorner[1], point[1]), bottom = Math.max(videoCorner[1], point[1]);
  videoCorner = null;
  if (right - left < .08 || bottom - top < .08) {
    el("import-status").textContent = "框太小，請重新選取完整路口的兩個對角。";
    return;
  }
  drawVideoRegion([left, top, right, bottom]);
  el("import-status").textContent = "路口範圍已設定。";
});

el("video-analyze").addEventListener("click", async () => {
  const file = importFile.files[0];
  const source = importFormat.value;
  const csv = source === "csv";
  if (importing || !file) return;
  if (playing) stop();
  importing = true;
  importFormat.disabled = true;
  importFile.disabled = true;
  el("video-analyze").disabled = true;
  el("import-progress").hidden = csv;
  el("import-progress").value = 0;
  const status = el("import-status");
  status.textContent = csv ? "正在讀取 CSV…" : "正在上傳影片…";
  try {
    let response = await fetch(csv ? "/api/traffic-csv" : "/api/video", {method: "POST", body: file,
      headers: csv ? {} : {"X-Video-Region": JSON.stringify(videoRegion),
        "X-Entry-Margin": String(Number(el("entry-margin").value) / 100)}});
    let report = await response.json();
    if (!response.ok) throw Error(report.error || "檔案上傳失敗。");
    while (report.status === "analyzing") {
      el("import-progress").value = report.progress;
      status.textContent = `分析中 ${report.progress}% · 已辨識 ${report.tracks} 條完整路徑`;
      await new Promise(resolve => setTimeout(resolve, 900));
      response = await fetch("/api/video");
      if (!response.ok) throw Error("無法讀取影片分析進度。");
      report = await response.json();
    }
    if (report.status !== "ready") throw Error(report.error || "沒有可模擬的車流。");
    el("import-progress").value = 100;
    if (!csv) {
      el("video-csv").hidden = false;
      el("track-csv").hidden = false;
    }
    const scenario = el("scenario");
    scenario.querySelector('[value="video"]').hidden = false;
    scenario.value = "video";
    importSource = source;
    mode = "signal";
    if (playing) stop();
    status.textContent = csv ? `CSV 已匯入 ${report.tracks} 輛 · 正在搜尋清空時序…`
      : `影片已辨識 ${report.tracks} 條完整路徑 · 正在搜尋清空時序…`;
    el("live-tab").click();
    while (locked) await new Promise(resolve => setTimeout(resolve, 50));
    if (await refresh("/api/start", {mode, scenario: "video", advisor: "agent", goal: "clearance",
      seed: 981, import_source: source})) {
      status.textContent = csv ? `CSV 已匯入 ${report.tracks} 輛，模擬已開始。`
        : `影片 ${report.duration} 秒 · 完整路徑 ${report.tracks} 條 · 模擬已開始。`;
      togglePlayback();
      el("map").scrollIntoView({block: "center"});
    } else {
      throw Error(el("error").textContent || "模擬啟動失敗，請按重設重試。");
    }
  } catch (error) {
    status.textContent = error.message;
    el("import-progress").hidden = true;
  } finally {
    importing = false;
    importFormat.disabled = false;
    importFile.disabled = false;
    el("video-analyze").disabled = false;
  }
});
