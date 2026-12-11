import { useEffect, useRef } from "react";

// type order as in the backend: 0 = ROCK, 1 = PAPER, 2 = SCISSORS
const TYPE_INFO = [
  { color: "#9e9e9e", emoji: "🪨", glow: "rgba(158, 158, 158, 0.3)" },
  { color: "#60a5fa", emoji: "📄", glow: "rgba(96, 165, 250, 0.3)" },
  { color: "#f87171", emoji: "✂️", glow: "rgba(248, 113, 113, 0.3)" },
];

// Smooth playback: the server sends one state per simulation step (30/s at 1x, 7.5/s at 0.25x).
// The canvas is redrawn on every display frame and agent positions are interpolated from the
// previous state to the latest one over the measured time between states. This shows the motion
// one step late (33 ms at 1x), in exchange for no visible jumps between steps.
const MAX_INTERVAL_MS = 500; // longer gaps (pause, reconnect) are not interpolated

// Every agent type is drawn once into a small offscreen canvas (glow, circle, emoji) and the frame
// only copies these sprites. Drawing shadowBlur and emoji text for 30 agents on every display frame
// kept an integrated GPU at ~90 %. The sprites are rebuilt only when the agent size changes.
const GLOW_BLUR = 8;
const sprites = { radiusPx: null, images: [] };

function getSprites(radiusPx) {
  if (sprites.radiusPx === radiusPx) return sprites.images;
  const half = Math.ceil(radiusPx + 2 * GLOW_BLUR); // room for the glow around the circle
  const fontSize = Math.max(10, Math.floor(radiusPx * 1.6));
  sprites.images = TYPE_INFO.map((info) => {
    const c = document.createElement("canvas");
    c.width = c.height = 2 * half;
    const ctx = c.getContext("2d");
    ctx.shadowColor = info.glow;
    ctx.shadowBlur = GLOW_BLUR;
    ctx.beginPath();
    ctx.arc(half, half, radiusPx, 0, Math.PI * 2);
    ctx.fillStyle = info.color + "33";
    ctx.fill();
    ctx.strokeStyle = info.color + "26";
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.shadowBlur = 0;
    ctx.font = `${fontSize}px serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(info.emoji, half, half);
    return { canvas: c, half };
  });
  sprites.radiusPx = radiusPx;
  return sprites.images;
}

function draw(ctx, size, snapshot, prev, t) {
  ctx.clearRect(0, 0, size, size);
  if (!snapshot) return;

  // board and agent size come from the server (from the model's config.json)
  const cell = size / snapshot.board_size;
  const images = getSprites(snapshot.agent_radius * cell);

  snapshot.agents.forEach(([x, y, type], i) => {
    const from = prev ? prev.agents[i] : null;
    const cx = (from ? from[0] + (x - from[0]) * t : x) * cell;
    const cy = (from ? from[1] + (y - from[1]) * t : y) * cell;
    const { canvas, half } = images[type];
    ctx.drawImage(canvas, cx - half, cy - half);
  });
}

export default function Board({ snapshot }) {
  const canvasRef = useRef(null);
  const frames = useRef({ prev: null, curr: null, arrived: 0, interval: 33, speed: null });

  // a new state from the server: the last drawn one becomes the start of the interpolation
  useEffect(() => {
    const f = frames.current;
    if (snapshot && snapshot.speed !== f.speed) {
      f.speed = snapshot.speed; // speed switch: start from the nominal step time right away
      f.interval = (snapshot.tick_seconds * 1000) / snapshot.speed;
    }
    if (f.curr && snapshot && snapshot.step === f.curr.step &&
        snapshot.agents.length === f.curr.agents.length) {
      f.curr = snapshot; // same step re-sent (stop, speed change): keep the running animation
      return;
    }
    const now = performance.now();
    const gap = now - f.arrived;
    const continues =
      f.curr && snapshot &&
      snapshot.step === f.curr.step + 1 &&
      snapshot.agents.length === f.curr.agents.length &&
      gap < MAX_INTERVAL_MS;
    f.prev = continues ? f.curr : null;
    f.interval = continues ? 0.8 * f.interval + 0.2 * gap : f.interval; // smoothed against network jitter
    f.curr = snapshot;
    f.arrived = now;
  }, [snapshot]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");
    let raf;
    const drawn = { curr: undefined, t: -1 };
    const loop = () => {
      const f = frames.current;
      const t = Math.min(1, (performance.now() - f.arrived) / Math.max(f.interval, 1));
      // nothing moved since the last frame (paused, or waiting for the next state): skip the redraw
      if (f.curr !== drawn.curr || t !== drawn.t) {
        draw(ctx, canvas.width, f.curr, f.prev, t);
        drawn.curr = f.curr;
        drawn.t = t;
      }
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, []);

  return <canvas ref={canvasRef} width={700} height={700} className="board" />;
}
