"use strict";

// The board stands up: +x (towards the sky) is up, +y (the duck's left) is left.
const VIEW = { xMin: -0.3, xMax: 2.7, yMin: -0.5, yMax: 0.5 };
const CHALK = ["#b8e6c7", "#b3d6f2", "#f5c4d4", "#f5edb3", "#d6c4f0"];
const SQUARE_COLOUR = { 1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 0, 7: 1, 8: 3, 9: 2, 10: 4 };
const STATE_MS = 250;
const PICTURE_MS = 100;

const $ = (id) => document.getElementById(id);
const squares = new Map();
let state = null;
let view = "angled";
let replyTimer = 0;

const left = (y) => (VIEW.yMax - y) / (VIEW.yMax - VIEW.yMin) * 100;
const top_ = (x) => (VIEW.xMax - x) / (VIEW.xMax - VIEW.xMin) * 100;

function place(element, x0, x1, y0, y1) {
  element.style.left = `${left(y1)}%`;
  element.style.top = `${top_(x1)}%`;
  element.style.width = `calc(${left(y0) - left(y1)}% + 3px)`;
  element.style.height = `calc(${top_(x0) - top_(x1)}% + 3px)`;
}

function addSquare(id, x0, x1, y0, y1) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "square";
  button.textContent = id;
  button.style.background = CHALK[SQUARE_COLOUR[id]];
  button.addEventListener("click", () => {
    send(document.querySelector("input[name=mode]:checked").value, { square: id });
  });
  place(button, x0, x1, y0, y1);
  $("board").insertBefore(button, $("overlay"));
  squares.set(id, button);
  return button;
}

function buildBoard(board) {
  for (const s of board.squares) addSquare(s.id, ...s.x, ...s.y);
  const { id, x, y, radius } = board.sky;
  const sky = addSquare(id, x, x + radius, y - radius, y + radius);
  sky.classList.add("sky");
  sky.setAttribute("aria-label", `${id}, the sky`);

  const [hx, hy] = board.home;
  const home = $("home");
  place(home, hx - 0.13, hx + 0.13, hy - 0.13, hy + 0.13);

  $("overlay").setAttribute("viewBox", "0 0 100 300");
  $("fiducials").append(...board.fiducials.map((f) => {
    const item = document.createElement("li");
    item.dataset.name = f.name;
    const dot = document.createElement("i");
    dot.style.setProperty("--colour", `rgb(${f.rgb.join(" ")})`);
    item.append(dot, f.name.replace("_", " "));
    return item;
  }));
}

function move(element, point, yaw = 0) {
  element.toggleAttribute("hidden", !point);
  if (!point) return;
  const turn = -yaw * 180 / Math.PI;
  element.setAttribute("transform",
    `translate(${left(point.y)} ${top_(point.x) * 3}) rotate(${turn})`);
}

function describe(activity) {
  const [what, square] = (activity || "").split(":");
  const name = square === "10" ? "the sky" : `square ${square}`;
  return {
    going_to_square: `Going to ${name}`,
    at_square: `On ${name}`,
    going_home: "Going home",
    at_home: "At home",
    fallen: "Fallen, getting up",
    idle: "Ready",
  }[what] || "Ready";
}

function showCamera(camera) {
  const line = $("calibration");
  const detail = $("calibration-detail");
  const texts = {
    searching: "Calibrating the camera…",
    calibrated: "Camera calibrated",
    moving: "The camera moved. Waiting for it to be still…",
    lost: "Camera not calibrated",
  };
  line.textContent = camera ? texts[camera.state] : "Camera not available";
  line.classList.toggle("bad", !camera || camera.state === "lost" || camera.state === "moving");

  const seen = camera ? camera.visible : [];
  for (const item of $("fiducials").children) {
    item.classList.toggle("seen", seen.includes(item.dataset.name));
    item.title = seen.includes(item.dataset.name) ? "In view" : "Not in view";
  }

  if (!camera) {
    detail.textContent = "";
  } else if (camera.state === "lost") {
    detail.textContent = seen.length < 3
      ? `It sees ${seen.length} of the 4 markers and needs at least 3. Point it at the board.`
      : "It needs the four markers, or three and the duck, clearly in view.";
  } else if (camera.state === "calibrated") {
    const parts = [camera.used.length === 4 ? "From the 4 markers" : "From 3 markers and the duck"];
    if (camera.duck_error_m !== null) {
      parts.push(`duck seen ${Math.round(camera.duck_error_m * 100)} cm from its reported position`);
    }
    parts.push(`calibrated ${camera.calibrations} ${camera.calibrations === 1 ? "time" : "times"}`);
    detail.textContent = `${parts.join(", ")}.`;
  } else {
    detail.textContent = "The ball is not tracked meanwhile.";
  }
}

function show() {
  const connected = state !== null;
  const duck = connected ? state.duck : null;
  const ready = duck !== null;
  $("activity").textContent = !connected ? "No connection with the panel's server"
    : !ready ? "Waiting for the duck…" : describe(state.activity);

  const kicking = document.querySelector("input[name=mode]:checked").value === "kick_to_square";
  const canKick = connected && state.kick === "ready";
  const homeward = ready && (state.kick === "settling" || state.activity === "going_home");
  $("hint").textContent = !kicking || !ready || canKick ? ""
    : homeward ? "Wait for the duck to be steady at home."
      : "The duck kicks from home. Send it home first.";
  const target = ready && /^going_to_square:/.test(state.activity) ? Number(state.activity.split(":")[1]) : 0;
  for (const [id, button] of squares) {
    button.disabled = !ready || (kicking && !canKick);
    button.classList.toggle("target", id === target);
  }
  $("home").classList.toggle("target", ready && state.activity === "going_home");
  for (const button of document.querySelectorAll("[data-action=go_home]")) button.disabled = !ready;

  move($("duck"), duck, duck ? duck.yaw : 0);
  move($("ball"), connected ? state.ball : null);
  showCamera(connected ? state.camera : null);
  $("simulated").hidden = !(connected && state.simulated);
}

function reply(message) {
  clearTimeout(replyTimer);
  $("reply").textContent = message;
  if (message) replyTimer = setTimeout(() => reply(""), 6000);
}

async function send(action, extra = {}) {
  try {
    const response = await fetch("/api/command", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action, ...extra }),
      signal: AbortSignal.timeout(3000),
    });
    const result = await response.json();
    reply(response.ok ? "" : result.error);
  } catch {
    reply("The order did not get through. Is the game running?");
  }
}

async function getJson(path) {
  const response = await fetch(path, { signal: AbortSignal.timeout(3000) });
  if (!response.ok) throw new Error(response.statusText);
  return response.json();
}

async function followState() {
  try {
    if (squares.size === 0) buildBoard(await getJson("/api/board"));
    state = await getJson("/api/state");
  } catch {
    state = null;
  }
  show();
  setTimeout(followState, STATE_MS);
}

// One request at a time: a slow link gets fewer images, not a queue of them.
async function followPicture() {
  const picture = $("picture");
  try {
    if (!document.hidden) {
      const response = await fetch(`/camera/${view}.jpg`, { signal: AbortSignal.timeout(3000) });
      if (!response.ok) throw new Error(response.statusText);
      const old = picture.src;
      picture.src = URL.createObjectURL(await response.blob());
      await picture.decode();
      if (old) URL.revokeObjectURL(old);
      picture.hidden = false;
    }
  } catch {
    picture.hidden = true;
  }
  $("no-picture").hidden = !picture.hidden;
  setTimeout(followPicture, picture.hidden ? 1000 : PICTURE_MS);
}

for (const button of document.querySelectorAll("[data-action]")) {
  button.addEventListener("click", () => send(button.dataset.action));
}
for (const button of document.querySelectorAll("[data-view]")) {
  button.addEventListener("click", () => {
    view = button.dataset.view;
    for (const other of document.querySelectorAll("[data-view]")) {
      other.setAttribute("aria-pressed", String(other === button));
    }
  });
}
for (const input of document.querySelectorAll("input[name=mode]")) input.addEventListener("change", show);

followState();
followPicture();
