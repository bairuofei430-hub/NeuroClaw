const stages = ["connect", "eeg", "imu", "ppg", "game"];

const stageMeta = {
  connect: ["设备连接", "READY"],
  eeg: ["EEG 校准", "REST + TASK"],
  imu: ["IMU", "LEFT 1s"],
  ppg: ["PPG 心率基线", "BASELINE 10s"],
  game: ["游戏运行", "00:30"],
};

const panels = {
  connect: document.querySelector("#connectPanel"),
  eeg: document.querySelector("#eegPanel"),
  imu: document.querySelector("#imuPanel"),
  ppg: document.querySelector("#ppgPanel"),
  game: document.querySelector("#gamePanel"),
};

const eegSequence = [
  { state: "REST", cue: "保持放松，注视屏幕。Rest 20s", duration: 3.2 },
  { state: "GRASP", cue: "请执行抓取动作：握拳 2 秒", duration: 3.0 },
  { state: "RELEASE", cue: "请放松手部，释放动作 2 秒", duration: 3.0 },
];

const imuSequence = [
  { state: "LEFT", cue: "向左移动手", duration: 2.0 },
  { state: "RIGHT", cue: "向右移动手", duration: 2.0 },
  { state: "UP", cue: "向上移动手", duration: 2.0 },
  { state: "DOWN", cue: "向下移动手", duration: 2.0 },
  { state: "CW", cue: "顺时针旋转手腕", duration: 2.0 },
  { state: "CCW", cue: "逆时针旋转手腕", duration: 2.0 },
];

let currentStage = "connect";
let tick = 0;
let gameSeconds = 30;
let score = 86;

let eegStepIndex = 0;
let eegStepStart = performance.now();
let eegBingoUntil = 0;
let eegStepLocked = false;

let imuStepIndex = 0;
let imuStepStart = performance.now();
let imuBingoUntil = 0;
let imuStepLocked = false;

let currentHr = null;
let restHr = null;
let ppgBaselineStart = performance.now();
let ppgBaselineLocked = false;
let ppgSamples = [];
let ppgHistory = [];
let latestRealPpgAt = 0;
let ppgPort = null;
let ppgReader = null;
let ppgHandshakeTimer = null;
let ppgByteCount = 0;
let ppgCrcRejects = 0;
let ppgLastHex = "";

function setStage(stage) {
  currentStage = stage;

  document.querySelectorAll(".stage-tab").forEach((button) => {
    button.classList.toggle("active", button.dataset.stage === stage);
  });

  Object.entries(panels).forEach(([key, panel]) => {
    panel.classList.toggle("visible", key === stage);
  });

  document.querySelector("#phaseLabel").textContent = stageMeta[stage][0];
  document.querySelector("#phaseTimer").textContent = stageMeta[stage][1];

  if (stage === "eeg") resetEegStateMachine();
  if (stage === "imu") resetImuStateMachine();
  if (stage === "ppg") resetPpgBaseline();
}

document.querySelectorAll(".stage-tab").forEach((button) => {
  button.addEventListener("click", () => setStage(button.dataset.stage));
});

document.querySelector("#prevBtn").addEventListener("click", () => {
  const index = stages.indexOf(currentStage);
  setStage(stages[(index - 1 + stages.length) % stages.length]);
});

document.querySelector("#nextBtn").addEventListener("click", () => {
  const index = stages.indexOf(currentStage);
  setStage(stages[(index + 1) % stages.length]);
});

document.querySelector("#runBtn").addEventListener("click", () => {
  const index = stages.indexOf(currentStage);
  setStage(stages[(index + 1) % stages.length]);
});

document.querySelector("#connectPpgBtn")?.addEventListener("click", () => {
  connectPpgSerial();
});

function drawGrid(ctx, width, height) {
  ctx.fillStyle = "#07090d";
  ctx.fillRect(0, 0, width, height);
  ctx.strokeStyle = "rgba(255, 255, 255, 0.09)";
  ctx.lineWidth = 1;

  for (let x = 0; x < width; x += 58) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, height);
    ctx.stroke();
  }
  for (let y = 0; y < height; y += 44) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
    ctx.stroke();
  }
}

function drawWave(canvas, options = {}) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  drawGrid(ctx, width, height);

  ctx.strokeStyle = options.color || "#45e7ff";
  ctx.lineWidth = 4;
  ctx.beginPath();

  for (let x = 0; x < width; x += 3) {
    const phase = (x + tick * (options.speed || 5)) / 36;
    const alpha = Math.sin(phase * 2.1) * 14;
    const beta = Math.sin(phase * 8.4) * 4;
    const burst = options.burst
      ? Math.sin(phase * 11) * 22 * Math.exp(-Math.pow((x - width * 0.58) / 170, 2))
      : 0;
    const y = height / 2 + alpha + beta + burst;
    if (x === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  if (options.window) {
    ctx.fillStyle = "rgba(98, 224, 92, 0.14)";
    ctx.fillRect(width * 0.52, 0, width * 0.2, height);
    ctx.strokeStyle = "rgba(98, 224, 92, 0.95)";
    ctx.lineWidth = 3;
    ctx.strokeRect(width * 0.52, 0, width * 0.2, height);
    ctx.fillStyle = "#62e05c";
    ctx.font = "900 24px Microsoft YaHei";
    ctx.fillText("GRASP", width * 0.55, 42);
  }
}

function resetEegStateMachine() {
  eegStepIndex = 0;
  eegStepStart = performance.now();
  eegBingoUntil = 0;
  eegStepLocked = false;
  updateEegPanel();
}

function updateEegPanel() {
  const step = eegSequence[eegStepIndex];
  const elapsed = (performance.now() - eegStepStart) / 1000;
  const remaining = Math.max(0, step.duration - elapsed);

  document.querySelector("#eegTarget").textContent = step.state;
  document.querySelector("#eegCountdown").textContent = eegStepLocked
    ? "已识别，切换中"
    : `检测中 ${remaining.toFixed(1)}s`;
  document.querySelector("#eegPanel .cue-strip h2").textContent = step.cue;

  document.querySelectorAll("[data-eeg-state]").forEach((pill) => {
    pill.classList.toggle("active", pill.dataset.eegState === step.state);
  });
  document.querySelector("#eegBingo").classList.toggle("show", performance.now() < eegBingoUntil);
}

function advanceEegStateMachine() {
  if (currentStage !== "eeg") return;

  const now = performance.now();
  const step = eegSequence[eegStepIndex];
  const elapsed = (now - eegStepStart) / 1000;

  if (!eegStepLocked && elapsed >= step.duration) {
    eegStepLocked = true;
    eegBingoUntil = now + 900;
    setTimeout(() => {
      eegStepIndex = (eegStepIndex + 1) % eegSequence.length;
      eegStepStart = performance.now();
      eegStepLocked = false;
      updateEegPanel();
    }, 900);
  }
  updateEegPanel();
}

function resetImuStateMachine() {
  imuStepIndex = 0;
  imuStepStart = performance.now();
  imuBingoUntil = 0;
  imuStepLocked = false;
  updateImuPanel();
}

function updateImuPanel() {
  const step = imuSequence[imuStepIndex];
  const elapsed = (performance.now() - imuStepStart) / 1000;
  const remaining = Math.max(0, step.duration - elapsed);

  document.querySelector("#imuCue").textContent = step.cue;
  document.querySelector("#imuCountdown").textContent = imuStepLocked
    ? "已识别，切换中"
    : `检测中 ${remaining.toFixed(1)}s`;
  document.querySelector("#imuDetected").textContent = `${step.state} DETECTED`;

  document.querySelectorAll("[data-imu-state]").forEach((node) => {
    node.classList.toggle("active", node.dataset.imuState === step.state);
  });
  document.querySelector("#imuBingo").classList.toggle("show", performance.now() < imuBingoUntil);
}

function advanceImuStateMachine() {
  if (currentStage !== "imu") return;

  const now = performance.now();
  const step = imuSequence[imuStepIndex];
  const elapsed = (now - imuStepStart) / 1000;

  if (!imuStepLocked && elapsed >= step.duration) {
    imuStepLocked = true;
    imuBingoUntil = now + 850;
    setTimeout(() => {
      imuStepIndex = (imuStepIndex + 1) % imuSequence.length;
      imuStepStart = performance.now();
      imuStepLocked = false;
      updateImuPanel();
    }, 850);
  }
  updateImuPanel();
}

function resetPpgBaseline() {
  ppgBaselineStart = performance.now();
  ppgBaselineLocked = false;
  restHr = null;
  ppgSamples = [];
  document.querySelector("#restHr").textContent = "--";
  document.querySelector("#ppgCountdown").textContent =
    "等待 PPG 心率数据；收到数据后采集 10 秒并锁定 Rest HR。";
}

function ingestPpgHeartRate(hr) {
  const parsed = Number(hr);
  if (!Number.isFinite(parsed) || parsed <= 0) return;

  currentHr = Math.round(parsed);
  latestRealPpgAt = performance.now();
  ppgHistory.push({ t: latestRealPpgAt, hr: currentHr });
  ppgHistory = ppgHistory.slice(-120);
  setPpgDeviceStatus(`PPG 已连接，实时心率 ${currentHr} BPM`, true);
}

function setPpgDeviceStatus(message, connected = false) {
  const status = document.querySelector("#ppgDeviceStatus");
  const button = document.querySelector("#connectPpgBtn");
  if (status) status.textContent = message;
  if (button) {
    button.textContent = connected ? "PPG CONNECTED" : "CONNECT PPG";
    button.classList.toggle("connected", connected);
  }
}

window.updatePPG = (payload) => {
  if (typeof payload === "number") {
    ingestPpgHeartRate(payload);
    return;
  }
  if (payload && typeof payload === "object") {
    ingestPpgHeartRate(payload.hr ?? payload.pr ?? payload.heartRate);
  }
};

function connectPpgWebSocket() {
  try {
    const socket = new WebSocket("ws://127.0.0.1:8765");
    socket.addEventListener("message", (event) => {
      try {
        window.updatePPG(JSON.parse(event.data));
      } catch {
        ingestPpgHeartRate(event.data);
      }
    });
    socket.addEventListener("close", () => setTimeout(connectPpgWebSocket, 1500));
  } catch {
    setTimeout(connectPpgWebSocket, 1500);
  }
}

function crc8KsCm01(bytes) {
  let crc = 0;
  for (const byte of bytes) {
    let extract = byte;
    for (let i = 0; i < 8; i += 1) {
      const sum = (crc ^ extract) & 0x01;
      crc >>= 1;
      if (sum) crc ^= 0x8c;
      extract >>= 1;
    }
  }
  return crc & 0xff;
}

function parseKsCm01Buffer(buffer) {
  while (buffer.length >= 5) {
    const headerIndex = buffer.findIndex((value, index) => value === 0xaa && buffer[index + 1] === 0x55);
    if (headerIndex < 0) {
      buffer.length = 0;
      return;
    }
    if (headerIndex > 0) buffer.splice(0, headerIndex);
    if (buffer.length < 5) return;

    const length = buffer[3];
    const frameLength = 4 + length;
    if (buffer.length < frameLength) return;

    const frame = buffer.slice(0, frameLength);
    buffer.splice(0, frameLength);

    const expected = frame[frame.length - 1];
    const actual = crc8KsCm01(frame.slice(0, -1));
    if (actual !== expected) {
      ppgCrcRejects += 1;
      continue;
    }

    const token = frame[2];
    const type = frame[4];
    if (token === 0x53 && type === 0x01 && frame.length >= 11) {
      const pr = frame[6] | (frame[7] << 8);
      if (pr > 0 && pr < 260) ingestPpgHeartRate(pr);
    }
  }
}

async function connectPpgSerial() {
  setPpgDeviceStatus("正在请求串口权限...");
  if (!("serial" in navigator)) {
    setPpgDeviceStatus("当前浏览器不支持 Web Serial，请用 Chrome 或 Edge 打开 http://127.0.0.1:8080/");
    return;
  }

  try {
    if (ppgPort?.readable && ppgPort?.writable) {
      await sendPpgHandshake();
      return;
    }

    ppgPort = await navigator.serial.requestPort();
    await ppgPort.open({ baudRate: 38400, dataBits: 8, stopBits: 1, parity: "none", flowControl: "none" });
    ppgByteCount = 0;
    ppgCrcRejects = 0;
    ppgLastHex = "";
    setPpgDeviceStatus("已连接 PPG，等待心率数据", true);

    const buffer = [];
    ppgReader = ppgPort.readable.getReader();
    readPpgSerial(buffer);
    await sendPpgHandshake();

    clearInterval(ppgHandshakeTimer);
    ppgHandshakeTimer = window.setInterval(() => {
      if (hasFreshPpgData()) {
        clearInterval(ppgHandshakeTimer);
      } else {
        sendPpgHandshake();
      }
    }, 1500);
  } catch (error) {
    console.error(error);
    setPpgDeviceStatus(`PPG 连接失败：${error.message || error}`);
  }
}

function makeKsCm01Packet(token, type, data = []) {
  const packet = [0xaa, 0x55, token, data.length + 2, type, ...data];
  packet.push(crc8KsCm01(packet));
  return new Uint8Array(packet);
}

async function sendKsCm01Packet(token, type, data = []) {
  if (!ppgPort?.writable) return;
  const writer = ppgPort.writable.getWriter();
  try {
    await writer.write(makeKsCm01Packet(token, type, data));
  } finally {
    writer.releaseLock();
  }
}

async function sendPpgHandshake() {
  // KS-CM01 requires an ID query before it accepts active-upload control.
  await sendKsCm01Packet(0xff, 0x01);
  await new Promise((resolve) => setTimeout(resolve, 50));
  await sendKsCm01Packet(0x51, 0x02);
  await new Promise((resolve) => setTimeout(resolve, 50));
  await sendKsCm01Packet(0x50, 0x01, [0x00]);
  await new Promise((resolve) => setTimeout(resolve, 50));
  await sendKsCm01Packet(0x50, 0x02, [0x01]);
}

async function readPpgSerial(buffer) {
  try {
    while (true) {
      const { value, done } = await ppgReader.read();
      if (done) break;
      if (value) {
        ppgByteCount += value.length;
        ppgLastHex = [...value].slice(-8).map((byte) => byte.toString(16).padStart(2, "0")).join(" ");
        buffer.push(...value);
        parseKsCm01Buffer(buffer);
        if (!hasFreshPpgData()) {
          const note = ppgCrcRejects ? `，${ppgCrcRejects} 帧校验未通过` : "，等待 AA 55 参数帧";
          setPpgDeviceStatus(`已收 ${ppgByteCount}B${note}：${ppgLastHex}`, true);
        }
      }
    }
  } catch (error) {
    console.error(error);
    setPpgDeviceStatus(`PPG 数据读取中断：${error.message || error}`);
  } finally {
    clearInterval(ppgHandshakeTimer);
    try {
      ppgReader?.releaseLock();
      await ppgPort?.close();
    } catch {}
    ppgReader = null;
    ppgPort = null;
  }
}

window.connectPpgSerial = connectPpgSerial;

function hasFreshPpgData() {
  return performance.now() - latestRealPpgAt < 3500;
}

function drawImu(canvas) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  drawGrid(ctx, width, height);

  ctx.strokeStyle = "#1589ff";
  ctx.lineWidth = 5;
  ctx.beginPath();
  for (let i = 0; i < 130; i += 1) {
    const x = width * 0.78 - i * 5.2;
    const y = height * 0.52 + Math.sin(i / 7 + tick / 8) * 26 - i * 0.62;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  ctx.fillStyle = "#ffd33d";
  ctx.fillRect(width * 0.24, height * 0.38, 22, 22);
  ctx.fillStyle = "#f7f3df";
  ctx.font = "900 24px Microsoft YaHei";
  ctx.fillText(`${imuSequence[imuStepIndex].state} DETECTED`, width * 0.24 + 34, height * 0.38 + 21);
}

function drawPpg(canvas) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  drawGrid(ctx, width, height);

  if (ppgHistory.length < 2) {
    ctx.fillStyle = "#aeb6bf";
    ctx.font = "900 28px Microsoft YaHei";
    ctx.fillText("WAITING FOR REAL PPG DATA", 36, height / 2);
    return;
  }

  const values = ppgHistory.map((point) => point.hr);
  const min = Math.min(...values, restHr ?? Infinity) - 5;
  const max = Math.max(...values, restHr ?? -Infinity) + 5;
  const range = Math.max(10, max - min);

  ctx.strokeStyle = "#ff4b31";
  ctx.lineWidth = 4;
  ctx.beginPath();
  ppgHistory.forEach((point, index) => {
    const x = (index / Math.max(1, ppgHistory.length - 1)) * width;
    const y = height - ((point.hr - min) / range) * height;
    if (index === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  if (restHr) {
    const y = height - ((restHr - min) / range) * height;
    ctx.setLineDash([10, 10]);
    ctx.strokeStyle = "#62e05c";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#62e05c";
    ctx.font = "900 20px Microsoft YaHei";
    ctx.fillText(`REST HR ${restHr}`, 24, Math.max(26, y - 10));
  }
}

function updatePpgReadouts() {
  const fresh = hasFreshPpgData();
  document.querySelector("#heartRate").textContent = fresh ? `${currentHr} BPM` : "-- BPM";
  document.querySelector("#currentHr").textContent = fresh ? currentHr : "--";

  if (currentStage === "ppg" && !ppgBaselineLocked) {
    if (!fresh) {
      document.querySelector("#ppgCountdown").textContent =
        "等待 PPG 心率数据；收到数据后采集 10 秒并锁定 Rest HR。";
      document.querySelector("#restHr").textContent = "--";
      ppgBaselineStart = performance.now();
      ppgSamples = [];
    } else {
      const elapsed = (performance.now() - ppgBaselineStart) / 1000;
      const remaining = Math.max(0, 10 - elapsed);
      ppgSamples.push(currentHr);
      document.querySelector("#ppgCountdown").textContent =
        `基线采集中 ${remaining.toFixed(1)}s；10 秒后锁定 Rest HR，Current 保持实时变化。`;
      document.querySelector("#restHr").textContent = "--";

      if (elapsed >= 10) {
        const sum = ppgSamples.reduce((acc, value) => acc + value, 0);
        restHr = Math.round(sum / Math.max(1, ppgSamples.length));
        ppgBaselineLocked = true;
      }
    }
  }

  if (ppgBaselineLocked || currentStage !== "ppg") {
    document.querySelector("#restHr").textContent = restHr ?? "--";
    if (currentStage === "ppg" && restHr) {
      document.querySelector("#ppgCountdown").textContent =
        `Rest HR 已锁定为 ${restHr}，Current 继续实时变化。`;
    }
  }

  const excited = Boolean(fresh && restHr && currentHr >= restHr * 1.3);
  document.querySelector("#heartIcon").classList.toggle("beating", fresh);
  document.querySelector("#gamePpg").textContent = excited ? "EXCITED" : fresh ? "CALM" : "NO DATA";
  document.querySelector("#gamePpg").parentElement.classList.toggle("danger", excited);
}

function updateGameReadouts() {
  if (currentStage === "game") {
    gameSeconds = Math.max(0, gameSeconds - 0.02);
    const m = String(Math.floor(gameSeconds / 60)).padStart(2, "0");
    const s = String(Math.floor(gameSeconds % 60)).padStart(2, "0");
    document.querySelector("#gameTimer").textContent = `${m}:${s}`;
    score = 86 + Math.floor(Math.sin(tick / 12) * 8);
    document.querySelector("#scoreValue").textContent = String(score).padStart(3, "0");
  } else {
    gameSeconds = 30;
  }
}

function updateEventLog() {
  const ppgState = !hasFreshPpgData()
    ? "无数据"
    : restHr && currentHr >= restHr * 1.3
      ? "心率升高"
      : "平稳";
  const events = [
    "EEG 抓取意图确认",
    "视觉锁定红色方块",
    "IMU 指令：机械臂向左",
    `PPG 状态：${ppgState}`,
    "夹爪闭合，目标拾取",
  ];
  const list = document.querySelector("#eventLog");
  list.innerHTML = "";
  events.slice(0, 3 + (tick % 3)).forEach((event, index) => {
    const li = document.createElement("li");
    li.textContent = `${String(index + 1).padStart(2, "0")}  ${event}`;
    list.appendChild(li);
  });
}

function animate() {
  tick += 1;
  const eegStep = eegSequence[eegStepIndex];
  drawWave(document.querySelector("#eegCanvas"), {
    color: eegStep.state === "REST" ? "#45e7ff" : "#62e05c",
    speed: eegStep.state === "REST" ? 4 : 7,
    burst: eegStep.state !== "REST",
    window: eegStep.state === "GRASP",
  });
  drawImu(document.querySelector("#imuCanvas"));
  drawPpg(document.querySelector("#ppgCanvas"));
  advanceEegStateMachine();
  advanceImuStateMachine();
  updatePpgReadouts();
  updateGameReadouts();
  updateEventLog();
  requestAnimationFrame(animate);
}

connectPpgWebSocket();
setStage("connect");
animate();
