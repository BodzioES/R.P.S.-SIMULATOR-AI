import { useEffect, useRef } from "react";

// kolejnosc typow jak w backendzie: 0 = ROCK, 1 = PAPER, 2 = SCISSORS
const TYPE_INFO = [
  { color: "#9e9e9e", emoji: "🪨", glow: "rgba(158, 158, 158, 0.3)" },
  { color: "#60a5fa", emoji: "📄", glow: "rgba(96, 165, 250, 0.3)" },
  { color: "#f87171", emoji: "✂️", glow: "rgba(248, 113, 113, 0.3)" },
];

export default function Board({ snapshot }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const size = canvas.width;
    ctx.clearRect(0, 0, size, size);
    if (!snapshot) return;

    // rozmiar planszy i agentow przychodzi z serwera (z config.json modelu)
    const boardSize = snapshot.board_size;
    const cell = size / boardSize;
    const radiusPx = snapshot.agent_radius * cell;
    const fontSize = Math.max(10, Math.floor(radiusPx * 1.6));

    for (const [x, y, type] of snapshot.agents) {
      const info = TYPE_INFO[type];
      const cx = x * cell;
      const cy = y * cell;

      ctx.shadowColor = info.glow;
      ctx.shadowBlur = 8;
      ctx.beginPath();
      ctx.arc(cx, cy, radiusPx, 0, Math.PI * 2);
      ctx.fillStyle = info.color + "33";
      ctx.fill();
      ctx.strokeStyle = info.color + "26";
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.shadowBlur = 0;

      ctx.font = `${fontSize}px serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(info.emoji, cx, cy);
    }
  }, [snapshot]);

  return <canvas ref={canvasRef} width={700} height={700} className="board" />;
}
