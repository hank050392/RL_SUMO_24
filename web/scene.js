"use strict";

const videoScene = (() => {
  const $ = (id) => document.getElementById(id);
  const calibration = $("scene-calibration");
  const background = $("scene-background"), pins = $("scene-pins");
  const canvas = $("map");
  const status = $("scene-description"), generateButton = $("scene-generate");
  const play = $("scene-play"), slider = $("scene-time"), speed = $("scene-speed");
  const layout = $("scene-type"), radius = $("scene-radius");
  let path, center, arms = [], laneCounts = [], simulation, position = 0, lastTime, animation = 0, building = false, hasBackground = false;

  const goal = $("goal"), priorityArm = $("priority-arm");
  let mode = "signal", commands = [], review, reviewTime = -1, acting = false, runningConfig;

  const logLimit = 500;
  const logHeader = ["模擬時間（秒）", "模式", "建議", "執行目標", "操作", "資料來源"];
  const log = [];
  let sourceName = "", nextSignal = 0;
  let transitionEnd = null;
  const advance = document.createElement("button");
  advance.type = "button";
  advance.hidden = true;
  $("manual-choices").append(advance);

  function isGreen(state) {
    return /[Gg]/.test(state ?? "") && !/y/i.test(state);
  }

  // SUMO can extend all-red until pedestrians leave the crossing.
  function nextGreen(time) {
    return simulation.signals.find(([at, state]) => at > time && isGreen(state))?.[0]
      ?? simulation.duration;
  }

  function resetLog() {
    log.length = 0;
    emptyRow("log", logHeader.length, "本輪尚無操作紀錄。");
    $("download-log").disabled = true;
  }

  function record(time, actionMode, suggested, target, action) {
    const entry = [time.toFixed(1), actionMode, suggested, target, action, sourceName];
    const table = $("log");
    if (!log.length) table.replaceChildren();
    log.push(entry);
    table.prepend(makeRow(entry));
    if (log.length > logLimit) {
      log.shift();
      table.lastElementChild.remove();
    }
    $("download-log").disabled = false;
  }

  function makeRow(values, selected = false) {
    const row = document.createElement("tr");
    if (selected) row.classList.add("chosen");
    for (const value of values) {
      const cell = document.createElement("td");
      cell.textContent = value;
      row.append(cell);
    }
    return row;
  }

  function appendRow(body, values, selected = false) {
    body.append(makeRow(values, selected));
  }

  function emptyRow(id, columns, message) {
    const body = $(id);
    body.replaceChildren();
    appendRow(body, [message]);
    const cell = body.firstElementChild.firstElementChild;
    cell.colSpan = columns;
    cell.className = "empty";
  }

  function phaseLabel(phase, index) {
    if (phase.pedestrian && !phase.movements.length) return `方案 ${index + 1}｜行人專用`;
    const incoming = [...new Set(phase.movements.map(([from]) => from))];
    return `方案 ${index + 1}｜入口 ${incoming.join("、")}${phase.pedestrian ? "與行人" : ""}`;
  }

  function observe(time) {
    const frame = simulation.frames[Math.min(simulation.frames.length - 1, Math.floor(time * 2))];
    const vehicles = frame?.[1] ?? [];
    const pedestrians = frame?.[2] ?? [];
    const queues = new Map(simulation.approaches.map(arm => [arm.number, 0]));
    const traffic = new Map();
    const longestWait = new Map();
    const priority = Number(priorityArm.value);
    const weight = (a, b) => traffic.get(a * 32 + b) ?? 0;
    for (const [id, , , , arm, speed, wait = 0] of vehicles) {
      if (!arm) continue;
      const movement = arm * 32 + simulation.demand[id][2];
      if (speed < .1) {
        queues.set(arm, queues.get(arm) + 1);
        longestWait.set(movement, Math.max(longestWait.get(movement) ?? 0, wait));
      }
      traffic.set(movement, (traffic.get(movement) ?? 0) + (speed < .1 ? 2 : .25));
    }
    const active = simulation.signals.findLast(([at]) => at <= time);
    const plannedState = simulation.agent_signals.findLast(([at]) => at <= time)?.[1];
    const planned = /[Gg]/.test(plannedState ?? "") ? plannedState
      : simulation.agent_signals.find(([at, state]) => at > time && /[Gg]/.test(state))?.[1];
    const green = isGreen(active?.[1]);
    const locked = !green || time - active[0] < simulation.minimum_green_s;
    const candidates = simulation.phases.map((phase, index) => {
      const current = green && phase.state === active[1];
      const vehicleDemand = phase.movements.reduce((sum, [a, b]) => sum + weight(a, b), 0);
      const walkingDemand = phase.pedestrian ? pedestrians.filter(([, , speed]) => speed < .1).length : 0;
      const road = vehicleDemand + walkingDemand;
      let bonus = 0;
      if (goal.value === "priority") {
        bonus = 2 * phase.movements.reduce((sum, [a, b]) => sum + (a === priority ? weight(a, b) : 0), 0);
      } else if (goal.value === "longest") {
        bonus = Math.max(0, ...phase.movements.map(([a, b]) => longestWait.get(a * 32 + b) ?? 0)) / 5;
      }
      const plan = phase.state === planned ? 1 : 0;
      return {index, label: phaseLabel(phase, index), current, road, bonus, plan, allowed: current || !locked,
        total: road + bonus + plan};
    });
    const best = candidates.filter(candidate => candidate.allowed)
      .sort((a, b) => b.total - a.total || Number(b.current) - Number(a.current))[0];
    return {queues, candidates, pedestrians: pedestrians.length, best, current: candidates.find(candidate => candidate.current),
      total: [...queues.values()].reduce((sum, count) => sum + count, 0),
      greenRemaining: green ? Math.max(0, simulation.minimum_green_s - (time - active[0])) : 0,
      arrived: simulation.arrivals.filter(at => at <= time).length};
  }

  function renderControl(time, force = false) {
    if (!simulation || (!force && time === reviewTime)) return;
    reviewTime = time;
    review = observe(time);
    const {queues, candidates, total, arrived, best} = review;
    const priority = Number(priorityArm.value);
    $("scene-queue").textContent = `${total} 輛`;
    $("priority-label").textContent = goal.value === "priority" ? `入口 ${priority} 排隊` : "最高入口排隊";
    const highest = Math.max(0, ...queues.values());
    $("scene-priority-queue").textContent = `${goal.value === "priority" ? queues.get(priority) ?? 0 : highest} 輛`;
    $("scene-arrived").textContent = `${arrived} 輛`;
    $("scene-pedestrians").textContent = simulation.pedestrians ? `${review.pedestrians} 人` : "—";

    const directions = $("directions");
    directions.classList.toggle("empty", !queues.size);
    directions.replaceChildren();
    if (!queues.size) directions.textContent = "目前沒有入口資料。";
    for (const [arm, count] of [...queues].sort(([a], [b]) => a - b)) {
      const line = document.createElement("div");
      line.className = "approach";
      if (goal.value === "priority" && arm === priority) line.classList.add("west");
      const label = document.createElement("span");
      const bar = document.createElement("span");
      const fill = document.createElement("i");
      const value = document.createElement("span");
      label.textContent = `入口 ${arm}`;
      bar.className = "bar";
      fill.style.width = `${count / Math.max(10, highest) * 100}%`;
      bar.append(fill);
      value.textContent = `${count} 輛`;
      line.append(label, bar, value);
      directions.append(line);
    }
    const lastCommand = commands.at(-1)?.[0] ?? -1;
    const enabled = !acting && !building && time > lastCommand &&
      time < simulation.duration && arrived < simulation.vehicles;
    const finished = time >= simulation.duration || arrived >= simulation.vehicles;
    advance.hidden = !candidates.length || acting || building || finished || (enabled && Boolean(best));
    advance.textContent = time <= lastCommand ? "回到最近一次指揮後" : "前進至切換結束";
    const buttons = $("manual-buttons");
    if (!buttons.children.length && candidates.length) {
      for (const candidate of candidates) {
        const button = document.createElement("button");
        button.textContent = candidate.label;
        button.addEventListener("click", () => decide("手動指定", candidate.index));
        buttons.append(button);
      }
    }
    for (const candidate of candidates) buttons.children[candidate.index].disabled = !enabled || !candidate.allowed;
    $("adopt").disabled = !enabled || !best;
    $("hold").disabled = !enabled || !candidates.length;
    $("manual").disabled = !candidates.length || acting || building;
    $("scene-advice").textContent = best ? best.current ? "維持目前放行" : best.label
      : candidates.length ? "等待號誌切換" : "圓環讓車";
    $("advice-text").textContent = best
      ? review.greenRemaining
        ? `最短綠燈尚有 ${review.greenRemaining.toFixed(1)} 秒。目前路口排隊 ${total} 輛。`
        : `建議 ${best.label}。目前路口排隊 ${total} 輛。`
      : candidates.length ? `黃燈或全紅期間暫停選擇，距切換結束 ${(nextGreen(time) - time).toFixed(1)} 秒。`
        : "這個路網依 SUMO 的環道優先規則通行。";
    if (finished && candidates.length) {
      $("scene-advice").textContent = arrived >= simulation.vehicles ? "車輛已全數通過" : "已到模擬終點";
      $("advice-text").textContent = "本輪車輛指揮已結束，可使用時間軸回看。";
    }
    $("score").textContent = time <= lastCommand ? "回看已執行的時相。請前進到最近一次指揮後繼續操作。"
      : best ? `總分 ${best.total.toFixed(1)}` : "";
    $("tradeoff").textContent = candidates.length
      ? "模型支持以本輪播放時序加分。路況分數已計入匯入的車流。"
      : "";
    if (!candidates.length) {
      emptyRow("candidate-rows", 6, "此路網採讓車規則。");
      return;
    }
    const table = $("candidate-rows");
    table.replaceChildren();
    for (const choice of candidates) {
      appendRow(table, [choice.label, choice.road.toFixed(1), choice.bonus.toFixed(1), "—",
        choice.plan ? "+1.0" : "—", choice.allowed ? choice.total.toFixed(1) : "暫不可選"], choice === best);
    }
  }

  function setMode(next) {
    mode = next;
    for (const option of ["signal", "manual"]) {
      $(option).classList.toggle("selected", option === mode);
      $(option).setAttribute("aria-pressed", String(option === mode));
    }
    $("agent-actions").hidden = mode === "manual";
    $("manual-choices").hidden = mode !== "manual";
  }

  function clearControls() {
    advance.hidden = true;
    commands = [];
    acting = false;
    reviewTime = -1;
    priorityArm.replaceChildren();
    $("manual-buttons").replaceChildren();
    $("directions").classList.add("empty");
    $("directions").textContent = "匯入車流後顯示入口。";
    $("control-error").textContent = $("score").textContent = $("tradeoff").textContent = "";
    $("advice-text").textContent = "匯入車流後顯示放行建議。";
    $("feedback-summary").textContent = "採用、略過或手動指定後，顯示執行結果。";
    $("feedback-values").textContent = $("feedback-next").textContent = "";
    $("adopt").disabled = $("hold").disabled = $("manual").disabled = true;
    emptyRow("candidate-rows", 6, "匯入後顯示可用方案。");
    setMode("signal");
  }

  let original = null, percent = 100;
  function sceneConfig() {
    return {percent, center, arms: arms.slice(), lane_counts: laneCounts.map(pair => pair.slice()), ring_radius: layout.value === "roundabout" ? Number(radius.value) / 100 : 0};
  }

  async function simulate(config) {
    let response = await fetch(path + "/simulate", {method: "POST",
      headers: {"Content-Type": "application/json", "X-Video-View": "scene"}, body: JSON.stringify(config)});
    if (response.status === 202) {
      const {job} = await response.json();
      const started = Date.now();
      do {
        await new Promise(resolve => setTimeout(resolve, 1200));
        status.textContent = `SUMO 排隊或模擬中，已等候 ${Math.floor((Date.now() - started) / 1000)} 秒…`;
        response = await fetch("/api/jobs/" + encodeURIComponent(job));
      } while (response.status === 202);
    }
    const data = await response.json();
    if (!response.ok) throw Error(data.error);
    return data;
  }

  async function decide(action, index) {
    if (!simulation || acting || building) return;
    pause();
    const source = path;
    const time = Math.floor(position * 2) / 2;
    const before = observe(time);
    if (time <= (commands.at(-1)?.[0] ?? -1) ||
        position >= simulation.duration || before.arrived >= simulation.vehicles) return;
    const target = action === "採用建議" ? before.best : action === "略過" ? before.current : before.candidates[index];
    if (action !== "略過" && !target?.allowed) return;
    acting = true;
    slider.disabled = play.disabled = $("reset").disabled = $("scene-edit").disabled = true;
    $("control-error").textContent = "";
    renderControl(time, true);
    try {
      if (target) {
        const updated = [...commands, [time, target.index]];
        const data = await simulate({...runningConfig, commands: updated});
        if (source !== path) return;
        commands = updated;
        data.bounds = simulation.bounds;
        simulation = data;
        slider.max = data.duration;
        renderComparison(data);
      }
      position = Math.min(simulation.duration, time + 5);
      const after = observe(position);
      const execution = target?.label ?? "等待目前號誌切換";
      record(time, action === "手動指定" ? "手動指揮" : "Agent 建議",
        before.best?.label ?? "等待切換", execution, action);
      $("feedback-summary").textContent = `${time.toFixed(1)} → ${position.toFixed(1)} 秒｜${action}｜${execution}`;
      $("feedback-values").textContent = `排隊 ${before.total} → ${after.total} 輛，已通行 ${before.arrived} → ${after.arrived} 輛。`;
      $("feedback-next").textContent = position >= simulation.duration
        ? "已到本輪模擬終點。"
        : after.best ? `下一步建議：${after.best.label}` : "下一步建議：等待號誌切換。";
    } catch (error) {
      if (source === path) $("control-error").textContent = error.message;
    } finally {
      if (source === path) {
        acting = false;
        slider.disabled = play.disabled = !simulation.duration;
        $("reset").disabled = false;
        $("scene-edit").disabled = !hasBackground;
        draw(true);
        finishTransition();
      }
    }
  }

  function downloadLog() {
    const rows = [logHeader, ...log.slice().reverse()];
    const csv = rows.map(row => row.map(value => {
      // Uploaded filenames can begin with spreadsheet formula characters.
      const safe = /^[\s=+@-]/.test(value) ? "'" + value : value;
      return '"' + safe.replaceAll('"', '""') + '"';
    }).join(",")).join("\r\n");
    const url = URL.createObjectURL(new Blob(["\ufeff", csv], {type: "text/csv;charset=utf-8"}));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "交通指揮操作紀錄.csv";
    anchor.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function prepare(surface) {
    const width = Math.round(surface.clientWidth * devicePixelRatio);
    const height = Math.round(surface.clientHeight * devicePixelRatio);
    if (!width || !height) return null;
    if (surface.width !== width || surface.height !== height) {
      surface.width = width;
      surface.height = height;
    }
    const context = surface.getContext("2d");
    context.setTransform(1, 0, 0, 1, 0, 0);
    context.clearRect(0, 0, width, height);
    return {width, height, context};
  }

  function drawPins() {
    const surface = prepare(pins);
    if (!surface || !center) return;
    const {width, height, context} = surface;
    context.lineWidth = 2 * devicePixelRatio;
    context.strokeStyle = "#f6d771";
    if (layout.value === "roundabout") {
      context.beginPath();
      context.arc(center[0] * width, center[1] * height, width * Number(radius.value) / 100, 0, Math.PI * 2);
      context.stroke();
    }
    for (const [index, point] of [center, ...arms].entries()) {
      const x = point[0] * width, y = point[1] * height;
      context.beginPath();
      context.arc(x, y, 10 * devicePixelRatio, 0, Math.PI * 2);
      context.fillStyle = index ? "#74e3db" : "#f6d771";
      context.fill();
      context.fillStyle = "#0d2630";
      context.font = `bold ${11 * devicePixelRatio}px sans-serif`;
      context.textAlign = "center";
      context.textBaseline = "middle";
      context.fillText(index ? String(index) : "+", x, y);
    }
  }

  function draw(force = false) {
    if (!simulation) return;
    const surface = prepare(canvas);
    if (!surface) return;
    const {width, height, context} = surface;
    const {bounds, lanes, junctions, frames, crossings, approaches, signals,
      centerlines = [], lane_dividers: laneDividers = []} = simulation;
    const backgroundShade = context.createLinearGradient(0, 0, width, height);
    backgroundShade.addColorStop(0, "#173c39");
    backgroundShade.addColorStop(1, "#182633");
    context.fillStyle = backgroundShade;
    context.fillRect(0, 0, width, height);
    const scale = Math.min((width - 42) / Math.max(12, bounds.right - bounds.left),
                           (height - 42) / Math.max(12, bounds.top - bounds.bottom));
    const point = (x, y) => [width / 2 + (x - (bounds.left + bounds.right) / 2) * scale,
                             height / 2 - (y - (bounds.top + bounds.bottom) / 2) * scale];
    function trace(shape) {
      if (!shape.length) return;
      context.beginPath();
      context.moveTo(...point(...shape[0]));
      for (const coordinates of shape.slice(1)) context.lineTo(...point(...coordinates));
    }
    function roundedFill(x, y, w, h, radius, color) {
      context.fillStyle = color;
      context.beginPath();
      context.roundRect(x, y, w, h, radius);
      context.fill();
    }
    context.lineJoin = "round";
    context.lineCap = "butt";
    context.strokeStyle = "#607684";
    context.lineWidth = 5.2 * scale;
    for (const lane of lanes) {trace(lane); context.stroke();}
    context.strokeStyle = "#263544";
    context.fillStyle = "#263544";
    context.lineWidth = 3.55 * scale;
    for (const lane of lanes) {trace(lane); context.stroke();}
    for (const polygon of junctions) {trace(polygon); context.closePath(); context.fill();}
    // Use the paired SUMO lanes for center markings on each imported approach.
    context.strokeStyle = "#d8b168";
    context.lineWidth = .16 * scale;
    for (const line of centerlines) {
      trace(line);
      context.stroke();
    }
    context.strokeStyle = "#8ca0af";
    context.lineWidth = .15 * scale;
    context.setLineDash([2.5 * scale, 3.2 * scale]);
    for (const line of laneDividers) {
      trace(line);
      context.stroke();
    }
    context.setLineDash([]);
    for (const crossing of crossings) {
      const [first] = crossing.shape;
      const last = crossing.shape.at(-1);
      const dx = last[0] - first[0], dy = last[1] - first[1];
      const length = Math.hypot(dx, dy);
      if (!length) continue;
      const count = Math.max(3, Math.round(length / 1.4));
      const [px, py] = point(...first);
      context.save();
      context.translate(px, py);
      context.rotate(Math.atan2(-dy, dx));
      context.fillStyle = "#d9e5ec";
      for (let i = 0; i < count; i++) {
        const stride = length * scale / count;
        context.fillRect((i + .23) * stride, -(crossing.width / 2 - .3) * scale,
          .54 * stride, (crossing.width - .6) * scale);
      }
      context.restore();
    }

    const colors = signals.findLast(([time]) => time <= position)?.[1] ?? "";
    const greenApproaches = [];
    let yellow = false;
    for (const approach of approaches) {
      const [a, b] = approach.line;
      const dx = b[0] - a[0], dy = b[1] - a[1];
      const [px, py] = point(...b);
      context.save();
      context.translate(px, py);
      context.rotate(Math.atan2(-dy, dx));
      if (colors && approach.links.length) {
        const lights = approach.links.map(index => colors[index]);
        const isGreen = lights.some(light => light === "G" || light === "g");
        const isYellow = lights.some(light => light === "y" || light === "Y");
        if (isGreen) greenApproaches.push(approach.number);
        yellow ||= isYellow;
        const color = isGreen ? "#66e6b4" : isYellow ? "#ffd077" : "#fb7e88";
        roundedFill(-3.1 * scale, 2.05 * scale, 2.6 * scale, 2.6 * scale, .65 * scale, "#0b1722");
        context.beginPath();
        context.arc(-1.8 * scale, 3.35 * scale, .84 * scale, 0, Math.PI * 2);
        context.fillStyle = color;
        context.fill();
      }
      context.restore();
      for (const [from, to] of approach.lane_ends ?? [approach.line]) {
        context.save();
        context.translate(...point(...to));
        context.rotate(Math.atan2(from[1] - to[1], to[0] - from[0]));
        context.fillStyle = "#f4f8fc";
        context.fillRect(-.38 * scale, -1.55 * scale, .38 * scale, 3.1 * scale);
        context.restore();
      }
      const distance = Math.hypot(dx, dy);
      if (!distance) continue;
      const [labelX, labelY] = point(b[0] - dx * 7 / distance, b[1] - dy * 7 / distance);
      const fontSize = 11 * devicePixelRatio;
      context.font = `600 ${fontSize}px system-ui`;
      context.textAlign = "center";
      context.textBaseline = "middle";
      const label = String(approach.number);
      const labelWidth = context.measureText(label).width + 10 * devicePixelRatio;
      roundedFill(labelX - labelWidth / 2, labelY - fontSize * .8, labelWidth, fontSize * 1.6,
        4 * devicePixelRatio, "#101e2bed");
      context.fillStyle = "#c2d3e2";
      context.fillText(label, labelX, labelY);
    }
    const phase = $("scene-phase");
    const walking = simulation.pedestrian_links?.some(i => /[Gg]/.test(colors?.[i] ?? ""));
    phase.textContent = walking ? (greenApproaches.length ? "人車放行" : "行人放行")
      : !colors ? "圓環讓車" : greenApproaches.length ? "放行中" : yellow ? "黃燈過渡" : "全紅／清空";
    phase.classList.toggle("transit", yellow || Boolean(colors && !greenApproaches.length && !walking));
    renderControl(Math.floor(position * 2) / 2, force === true);
    const frameIndex = Math.min(frames.length - 1, Math.floor(position * 2));
    const frame = frames[frameIndex];
    if (frame) {
      const upcoming = frames[frameIndex + 1];
      const next = new Map((upcoming?.[1] ?? []).map(vehicle => [vehicle[0], vehicle]));
      const progress = upcoming ? Math.min(1, (position - frame[0]) / (upcoming[0] - frame[0])) : 0;
      for (const [id, x, y, angle, arm, velocity] of frame[1]) {
        const target = next.get(id);
        const px = target ? x + (target[1] - x) * progress : x;
        const py = target ? y + (target[2] - y) * progress : y;
        context.save();
        context.translate(...point(px, py));
        const turn = target ? (target[3] - angle + 540) % 360 - 180 : 0;
        context.rotate((angle + turn * progress) * Math.PI / 180);
        context.scale(scale, scale);
        // SUMO reports the front bumper. The body extends back from that point.
        const carWidth = 1.8, length = 4.6;
        roundedFill(-carWidth / 2, 0, carWidth, length, .36, arm && velocity < .1 ? "#ffb773" : "#7cc6ff");
        roundedFill(-carWidth * .35, length * .23, carWidth * .7, length * .24, .15, "#24475e");
        roundedFill(-carWidth * .35, length * .71, carWidth * .7, length * .13, .12, "#34576c");
        context.fillStyle = "#eff8ff";
        for (const side of [-1, 1]) {
          context.beginPath();
          context.arc(side * carWidth * .29, length * .08, .14, 0, Math.PI * 2);
          context.fill();
        }
        context.restore();
      }
      for (const [x, y, speed] of frame[2] ?? []) {
        context.fillStyle = speed < .1 ? "#ffcd7c" : "#67e3b5";
        context.beginPath();
        const [px, py] = point(x, y);
        context.arc(px, py, Math.max(2.5, .48 * scale), 0, Math.PI * 2);
        context.fill();
      }
    }
    const seconds = Math.floor(position);
    $("scene-clock").textContent = `${String(Math.floor(seconds / 60)).padStart(2, "0")}:${String(seconds % 60).padStart(2, "0")}`;
    slider.value = position;
  }

  function pause() {
    if (animation) cancelAnimationFrame(animation);
    animation = 0;
    transitionEnd = null;
    play.textContent = "▶ 自動交管";
  }

  function finishTransition() {
    if (mode !== "manual" || !simulation || building || acting || animation) return;
    const time = Math.floor(position * 2) / 2;
    if (time <= (commands.at(-1)?.[0] ?? -1) || position >= simulation.duration) return;
    const state = observe(time);
    if (state.best || !state.candidates.length || state.arrived >= simulation.vehicles) return;
    transitionEnd = nextGreen(time);
    play.textContent = "暫停";
    lastTime = performance.now();
    animation = requestAnimationFrame(tick);
  }

  advance.addEventListener("click", () => {
    if (!simulation || acting || building) return;
    pause();
    const last = commands.at(-1)?.[0] ?? -1;
    position = Math.min(simulation.duration, Math.max(position, last + .5));
    const state = simulation.signals.findLast(([at]) => at <= position)?.[1];
    if (!isGreen(state)) position = nextGreen(position);
    draw(true);
  });

  function describeSignal(state) {
    if (!state) return simulation.comparison.signalized ? "等待時相" : "圓環讓車";
    const green = simulation.approaches.filter(approach => approach.links.some(index => /[Gg]/.test(state[index])));
    const walking = simulation.pedestrian_links?.some(i => /[Gg]/.test(state[i] ?? ""));
    if (green.length) return `入口 ${green.map(approach => approach.number).join("、")}${walking ? "與行人" : ""} 放行`;
    if (walking) return "行人放行";
    return /y/i.test(state) ? "黃燈過渡" : "全紅清空";
  }

  function recordPlayback(time, state, action) {
    const plan = commands.length ? "操作後時序" : simulation.comparison.agent ? "Q-learning 即時調整" : "SUMO 預設規則";
    record(time, "自動交管", plan, describeSignal(state), action);
  }

  function syncSignalCursor() {
    const index = simulation.signals.findIndex(([time]) => time > position);
    nextSignal = index < 0 ? simulation.signals.length : index;
  }

  function tick(now) {
    position = Math.min(transitionEnd ?? simulation.duration, position + (now - lastTime) * Number(speed.value) / 1000);
    lastTime = now;
    if (transitionEnd !== null) {
      draw();
      if (position < transitionEnd) animation = requestAnimationFrame(tick);
      else pause();
      return;
    }
    const signals = simulation.signals;
    while (nextSignal < signals.length && signals[nextSignal][0] <= position) {
      const [time, state] = signals[nextSignal++];
      recordPlayback(time, state, "號誌切換");
    }
    draw();
    if (position < simulation.duration) animation = requestAnimationFrame(tick);
    else {
      const incomplete = simulation.arrived < simulation.vehicles ||
        simulation.pedestrians_arrived < simulation.pedestrians;
      if (incomplete && !status.textContent.includes("未完全清空")) {
        status.textContent += " 到達模擬截止時間，未完全清空。";
      }
      recordPlayback(position, signals[nextSignal - 1]?.[1], incomplete ? "到達截止時間／未清空" : "完成播放");
      pause();
    }
  }

  function start() {
    if (!simulation?.duration) return;
    if (position >= simulation.duration) position = 0;
    syncSignalCursor();
    recordPlayback(position, simulation.signals[nextSignal - 1]?.[1], "開始播放");
    play.textContent = "暫停";
    lastTime = performance.now();
    animation = requestAnimationFrame(tick);
  }

  function rewind() {
    pause();
    position = 0;
    draw();
  }

  function renderLaneCounts() {
    const choices = $("scene-lane-counts");
    choices.replaceChildren();
    laneCounts.forEach(([inbound, outbound], index) => {
      const row = document.createElement("div");
      row.className = "scene-lane-row";
      const pin = document.createElement("span");
      pin.textContent = `圖釘 ${index + 1}`;
      row.append(pin);
      for (const [side, count] of [inbound, outbound].entries()) {
        const label = document.createElement("label");
        const select = document.createElement("select");
        const direction = side ? "出口車道" : "入口車道";
        label.textContent = direction;
        select.setAttribute("aria-label", `圖釘 ${index + 1} ${direction}`);
        for (let n = 1; n <= 6; n++) {
          const option = document.createElement("option");
          option.value = n;
          option.textContent = n;
          select.append(option);
        }
        select.value = count;
        select.addEventListener("change", () => { laneCounts[index][side] = Number(select.value); });
        label.append(select);
        row.append(label);
      }
      choices.append(row);
    });
  }

  function updateCalibration() {
    $("scene-radius-label").hidden = layout.value !== "roundabout";
    $("scene-lane-settings").hidden = !hasBackground || layout.value === "roundabout" || !arms.length;
    for (const select of $("scene-lane-counts").querySelectorAll("select")) select.disabled = building;
    generateButton.disabled = building || !center || arms.length < (layout.value === "roundabout" ? 3 : 2);
    drawPins();
  }

  function drawComparison() {
    if (!simulation) return;
    const chart = $("scene-comparison-chart");
    const {agent, baseline, controlled} = simulation.comparison;
    if (!agent && !baseline) return;
    const surface = prepare(chart);
    if (!surface) return;
    const {width, height, context} = surface;
    const dpi = devicePixelRatio;
    const total = simulation.vehicles || 1;
    const end = Math.max(1, agent?.arrivals.at(-1) ?? 0, baseline?.arrivals.at(-1) ?? 0, controlled?.arrivals.at(-1) ?? 0);
    const left = 43 * dpi, right = width - 24 * dpi, top = 16 * dpi, bottom = height - 32 * dpi;
    if (right <= left || bottom <= top) return;
    const x = (t) => left + (right - left) * t / end;
    const y = (n) => bottom - (bottom - top) * n / total;
    context.font = `${11 * dpi}px system-ui`;
    context.textAlign = "left";
    context.lineWidth = dpi;
    context.fillStyle = "#9bacc1";
    context.fillText("輛", 6 * dpi, 12 * dpi);
    context.fillText("秒", width - 14 * dpi, height - 7 * dpi);
    for (const n of new Set([0, Math.round(total / 2), total])) {
      context.strokeStyle = "#263b4e";
      context.beginPath();
      context.moveTo(left, y(n));
      context.lineTo(right, y(n));
      context.stroke();
      context.fillText(String(n), 14 * dpi, y(n) + 3 * dpi);
    }
    context.textAlign = "center";
    for (const time of [0, end / 2, end]) context.fillText(time.toFixed(1), x(time), height - 10 * dpi);
    for (const [result, color] of [[baseline, "#ffc089"], [agent, "#5ce0b4"], [controlled, "#c3a9fa"]]) {
      if (!result) continue;
      context.beginPath();
      context.moveTo(x(0), y(0));
      result.arrivals.forEach((time, index) => {
        context.lineTo(x(time), y(index));
        context.lineTo(x(time), y(index + 1));
      });
      context.lineTo(x(end), y(result.arrived));
      context.strokeStyle = color;
      context.lineWidth = 2 * dpi;
      context.stroke();
    }
  }

  function renderComparison(data) {
    const panel = $("scene-comparison");
    const {agent, baseline, baseline_type: basis, controlled, training_episodes: episodes, signalized} = data.comparison;
    const showPedestrians = data.pedestrians > 0;
    $("scene-comparison-title").textContent = !$("demand-source").hidden
      ? sourceName + "｜通行比較" : "路網通行比較";
    $("scene-comparison-description").textContent = showPedestrians ? "同一張 SUMO 路網、相同車流與行人需求"
      : "同一張 SUMO 路網、同一批車輛、相同到車時間與行駛路線";
    const seconds = (value) => value == null ? "—" : `${value.toFixed(1)} 秒`;
    const rows = $("scene-comparison-rows");
    rows.replaceChildren();
    const replayName = basis === "fixed" ? "SUMO 預設固定時制"
      : hasBackground ? "影片推估時序的 SUMO 重播" : "CSV 過線時序的 SUMO 重播";
    const rlName = "Q-learning（加久候懲罰）";
    const series = [[rlName, agent]];
    series.push([replayName, baseline]);
    if (controlled) series.push(["操作後模擬", controlled]);
    $("pedestrians-arrived-header").hidden = $("pedestrian-wait-header").hidden = !showPedestrians;
    for (const [name, result] of series) {
      const row = document.createElement("tr");
      const values = [name, result ? `${result.arrived}／${data.vehicles}` : "—",
                           result?.mean_wait_s == null ? "—" : `${result.mean_wait_s.toFixed(2)} 秒`,
                           seconds(result?.max_stop_s),
                           result?.over_60_count == null || !data.vehicles ? "—"
                             : `${(100 * result.over_60_count / data.vehicles).toFixed(1)}%（${result.over_60_count}/${data.vehicles}）`];
      if (showPedestrians) {
        values.push(result?.pedestrians_arrived == null ? "—" : `${result.pedestrians_arrived}／${data.pedestrians}`,
                    result?.pedestrian_mean_wait_s == null ? "—" : `${result.pedestrian_mean_wait_s.toFixed(2)} 秒`);
      }
      for (const value of values) {
        const cell = document.createElement("td");
        cell.textContent = value;
        row.append(cell);
      }
      rows.append(row);
    }
    let summary = "";
    if (!signalized) {
      summary = "圓環採讓車規則，本輪無號誌策略可比較。";
    } else if (!data.vehicles) {
      summary = "沒有可配對入口與出口的車輛。";
    } else {
      const incomplete = series.filter(([, result]) => result &&
        (result.arrived < data.vehicles || (showPedestrians && result.pedestrians_arrived < data.pedestrians)));
      if (incomplete.length) {
        const details = incomplete.map(([name, result]) => {
          const cars = data.vehicles - result.arrived;
          const people = showPedestrians ? data.pedestrians - result.pedestrians_arrived : 0;
          const counts = [cars ? `${cars} 輛車` : "", people ? `${people} 名行人` : ""].filter(Boolean);
          const trace = cars && result.vehicles_on_network != null && result.vehicles_not_seen != null
            ? `（最後一幀仍在路網 ${result.vehicles_on_network} 輛，整段軌跡未觀測到 ${result.vehicles_not_seen} 輛）` : "";
          return `${name}剩 ${counts.join("及")}未完成通行${trace}`;
        });
        summary = `最後一筆預定到達後再模擬約 ${data.clearance_window_s} 秒。${details.join("，")}。`;
      } else if (!showPedestrians && agent && baseline) {
        const difference = baseline.mean_wait_s - agent.mean_wait_s;
        const reference = basis === "observed" ? "影片推估時序" : "SUMO 固定時制";
        summary = Math.abs(difference) < .005 ? "兩組平均停等相同。"
          : `Q-learning 比${reference}平均每輛車${difference > 0 ? "少" : "多"}停等 ${Math.abs(difference).toFixed(2)} 秒。`;
      }
    }
    $("scene-comparison-summary").textContent = summary;
    $("scene-comparison-note").textContent = episodes
      ? "車輛平均停等統計已完成通行的車輛。最久連續停等和超過 60 秒比例以兩組每 0.5 秒的入口車道紀錄計算，涵蓋未抵達出口的車輛。"
        + (showPedestrians ? " 行人平均停等以完成步行的人為分母，按 SUMO 每 0.5 秒的速度記錄累計停下的時間。" : "")
      : "";
    const showChart = Boolean(agent || baseline);
    $("scene-comparison-chart").hidden = !showChart;
    $("scene-comparison-legend").hidden = !showChart;
    const baselineLabel = $("scene-comparison-legend").firstElementChild;
    baselineLabel.hidden = !baseline;
    $("controlled-series").hidden = !controlled;
    baselineLabel.lastChild.textContent = replayName;
    $("rl-series").lastChild.textContent = rlName;
    panel.hidden = false;
    drawComparison();
  }

  async function generate() {
    if (generateButton.disabled || acting) return;
    const source = path;
    building = true;
    updateCalibration();
    pause();
    if (simulation) renderControl(Math.floor(position * 2) / 2, true);
    slider.disabled = play.disabled = $("reset").disabled = $("scene-edit").disabled = true;
    status.textContent = "正在用 SUMO 訓練並試跑逐步號誌控制…";
    try {
      const config = sceneConfig();
      const data = await simulate(config);
      if (source !== path) return;
      runningConfig = config;
      const coordinates = data.lanes.flat();
      data.bounds = coordinates.reduce((bounds, [x, y]) => ({
        left: Math.min(bounds.left, x), right: Math.max(bounds.right, x),
        bottom: Math.min(bounds.bottom, y), top: Math.max(bounds.top, y)
      }), {left: Infinity, right: -Infinity, bottom: Infinity, top: -Infinity});
      simulation = data;
      $("scene-pedestrians-label").textContent = data.pedestrians ? "模擬中行人" : "行人等候";
      $("map-empty").hidden = true;
      clearControls();
      for (const arm of [...data.approaches].sort((a, b) => a.number - b.number)) {
        const option = document.createElement("option");
        option.value = arm.number;
        option.textContent = `入口 ${arm.number}`;
        priorityArm.append(option);
      }
      priorityArm.disabled = !data.phases.length;
      $("reset").disabled = false;
      calibration.open = false;
      position = 0;
      slider.max = data.duration;
      slider.disabled = play.disabled = !data.duration;
      $("scene-control-note").textContent = data.comparison.agent ? "自動播放呈現逐步 Q-learning 決策，可手動調整"
        : data.comparison.signalized ? "自動播放使用 SUMO 預設時制" : "圓環依 SUMO 讓車規則運行";
      renderComparison(data);
      $("scene-phase").textContent = data.signals.length ? "SUMO 號誌同步" : "圓環讓車";
      status.textContent = data.vehicles ? `納入 ${data.vehicles} 輛${data.pedestrians ? `、${data.pedestrians} 名行人` : ""}，SUMO 完成通行 ${data.arrived} 輛。`
        : "SUMO 路網已生成。沒有同時對應到入口與出口的完整軌跡。";
    } catch (error) {
      if (source !== path) return;
      calibration.open = hasBackground;
      status.textContent = error.message;
    } finally {
      if (source === path) {
        building = false;
        play.disabled = slider.disabled = !simulation?.duration;
        $("reset").disabled = !simulation;
        $("scene-edit").disabled = !hasBackground;
        updateCalibration();
        draw(true);
      }
    }
  }

  pins.addEventListener("click", (event) => {
    if (building) return;
    const box = pins.getBoundingClientRect();
    const point = [(event.clientX - box.left) / box.width, (event.clientY - box.top) / box.height];
    if (!center) center = point;
    else if (arms.length < 16) {
      arms.push(point);
      laneCounts.push([1, 1]);
      renderLaneCounts();
    }
    updateCalibration();
  });
  $("scene-restart").addEventListener("click", () => {
    if (building) return;
    center = null;
    arms = [];
    laneCounts = [];
    renderLaneCounts();
    updateCalibration();
    status.textContent = "請先點路口中心，再點各方向道路。";
  });
  layout.addEventListener("change", updateCalibration);
  radius.addEventListener("input", drawPins);
  generateButton.addEventListener("click", generate);
  play.addEventListener("click", () => {
    if (!animation) {
      start();
      return;
    }
    recordPlayback(position, simulation.signals[nextSignal - 1]?.[1], "暫停播放");
    pause();
  });
  background.addEventListener("load", drawPins);
  document.addEventListener("visibilitychange", () => { lastTime = performance.now(); });
  slider.addEventListener("input", () => {
    if (transitionEnd !== null) pause();
    position = Number(slider.value);
    syncSignalCursor();
    lastTime = performance.now();
    draw();
  });
  $("reset").addEventListener("click", rewind);
  $("scene-edit").addEventListener("click", () => {
    pause();
    calibration.open = !calibration.open;
    if (calibration.open) calibration.scrollIntoView({block: "nearest"});
  });
  $("signal").addEventListener("click", () => {
    if (transitionEnd !== null) pause();
    setMode("signal");
  });
  $("manual").addEventListener("click", () => {
    pause();
    setMode("manual");
    finishTransition();
  });
  $("adopt").addEventListener("click", () => decide("採用建議"));
  $("hold").addEventListener("click", () => decide("略過"));
  $("download-log").addEventListener("click", downloadLog);
  goal.addEventListener("change", () => {
    priorityArm.hidden = goal.value !== "priority";
    draw(true);
  });
  priorityArm.addEventListener("change", () => draw(true));
  new ResizeObserver(drawPins).observe(background);
  new ResizeObserver(draw).observe(canvas);
  new ResizeObserver(drawComparison).observe($("scene-comparison-chart"));

  async function open(id, filename, note = "", scale = 100) {
    if (acting || building) throw Error("請等目前的模擬完成。");
    const newPath = `/api/video/scene/${encodeURIComponent(id)}`;
    const response = await fetch(newPath);
    if (!response.ok) throw Error("無法取得路口資料。");
    const data = await response.json();
    pause();
    original = {id, filename, note};
    percent = scale;
    if (scale !== 100) {
      filename += " × " + scale + "%";
      note += " 本輪車流為原始需求的 " + scale + "%，行人需求維持原設定。";
    }
    path = newPath;
    resetLog();
    $("demand-source").textContent = note;
    $("demand-source").hidden = !note;
    sourceName = typeof filename === "string" ? filename.slice(0, 255) : "";
    building = false;
    simulation = null;
    $("scene-pedestrians-label").textContent = "行人等候";
    $("scene-pedestrians").textContent = "—";
    clearControls();
    arms = data.arms;
    laneCounts = data.lane_counts ?? arms.map(() => [1, 1]);
    renderLaneCounts();
    center = arms.length ? [.5, .5] : null;
    layout.value = "junction";
    hasBackground = data.has_background;
    if (hasBackground) background.src = path + "/background";
    calibration.hidden = !hasBackground;
    calibration.open = hasBackground && !arms.length;
    $("scene-edit").disabled = !hasBackground;
    $("scene-comparison").hidden = true;
    $("map-empty").hidden = false;
    $("map-empty").textContent = arms.length ? "正在規劃匯入路口…" : "請先校正路口形狀。";
    for (const key of ["scene-queue", "scene-priority-queue", "scene-arrived"]) {
      $(key).textContent = "—";
    }
    play.disabled = slider.disabled = $("reset").disabled = true;
    slider.value = 0;
    $("scene-clock").textContent = "00:00";
    $("scene-advice").textContent = "正在準備方案";
    $("scene-phase").textContent = "建立路網中";
    $("scene-control-note").textContent = "選好道路後生成 SUMO 路網";
    prepare(canvas);
    status.textContent = hasBackground ? "請確認入口位置，圓環可在校正區選擇並設定半徑。"
      : data.source === "json" ? "依 JSON 的道路、行穿線與到達資料生成場景。" : "CSV 車流使用通用四向路網。";
    updateCalibration();
    if (arms.length) await generate();
    if (!simulation) throw Error(status.textContent);
  }

  function metrics() {
    if (!simulation) return null;
    const {agent, baseline, baseline_type, controlled} = simulation.comparison;
    function values(row) {
      if (!row) return null;
      const {arrived, mean_wait_s, max_stop_s, over_60_count, pedestrian_mean_wait_s} = row;
      return {arrived, mean_wait_s, max_stop_s, over_60_count, pedestrian_mean_wait_s};
    }
    return {percent, vehicles: simulation.vehicles, baseline_type, agent: values(agent),
      baseline: values(baseline), manual: values(controlled)};
  }

  async function rescale(scale) {
    if (!original) throw Error("請先選擇路口或載入棒球場。");
    await open(original.id, original.filename, original.note, scale);
  }

  return {open, pause, metrics, rescale};
})();
