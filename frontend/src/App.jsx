import { useEffect, useState } from "react";

import Board from "./components/Board.jsx";
import Controls from "./components/Controls.jsx";
import PopulationChart from "./components/PopulationChart.jsx";
import SpeedControl from "./components/SpeedControl.jsx";
import StatsPanel from "./components/StatsPanel.jsx";
import { useWebSocket } from "./hooks/useWebSocket.js";

export default function App() {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const { latest, hello, error, connected, historyRef, send } = useWebSocket(
    `${proto}//${window.location.host}/ws`
  );

  const models = hello?.models ?? [];
  const [model, setModel] = useState(null);
  useEffect(() => {
    if (!model && hello?.default_model) setModel(hello.default_model);
  }, [hello, model]);

  const modelInfo = models.find((m) => m.name === model);

  return (
    <div className="app">
      <h1>RPS Simulator AI</h1>
      <Controls
        connected={connected}
        running={latest?.running}
        policy={latest?.policy}
        models={models}
        model={model}
        onModelChange={setModel}
        onStartRandom={() => send({ cmd: "start", mode: "random", model })}
        onStartBot={() => send({ cmd: "start", mode: "heuristic", model })}
        onStartTrained={() => send({ cmd: "start", mode: "trained", model })}
        onStop={() => send({ cmd: "stop" })}
        onReset={() => send({ cmd: "reset" })}
      />
      {error && <div className="error-bar">{error}</div>}
      <div className="layout">
        <div className="board-column">
          <Board snapshot={latest} />
          <SpeedControl
            speed={latest?.speed ?? 1}
            disabled={!connected}
            onChange={(value) => send({ cmd: "speed", value })}
          />
        </div>
        <div className="side">
          <StatsPanel snapshot={latest} />
          <h2>Populations</h2>
          <PopulationChart history={historyRef.current} />
          <div className="info">
            <p><strong>policy</strong><span>{latest?.policy ?? "-"}</span></p>
            <p>
              <strong>board</strong>
              <span>
                {latest
                  ? `${latest.board_size}×${latest.board_size}, ${latest.agents.length} agents, ` +
                    `max ${latest.episode_length} steps ` +
                    `(${((latest.episode_length * latest.tick_seconds) / latest.speed).toFixed(1)} s)`
                  : "-"}
              </span>
            </p>
            {modelInfo?.results?.best_vs_random && (
              <p>
                <strong>model K/D vs random</strong>
                <span>{modelInfo.results.best_vs_random.kd.toFixed(2)} (random ≈ 1.00)</span>
              </p>
            )}
            {modelInfo?.results?.best_vs_heuristic && (
              <p>
                <strong>model K/D vs bot</strong>
                <span>{modelInfo.results.best_vs_heuristic.kd.toFixed(2)} (&gt; 1.00 = beats the bot)</span>
              </p>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
