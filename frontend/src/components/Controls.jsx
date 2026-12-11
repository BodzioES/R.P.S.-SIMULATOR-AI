export default function Controls({
  connected,
  running,
  policy,
  models,
  model,
  onModelChange,
  onStartRandom,
  onStartBot,
  onStartTrained,
  onStop,
  onReset,
}) {
  const hasModel = models.length > 0;
  return (
    <div className="controls">
      <div className="control-group">
        <button onClick={onStartRandom} className="btn-random" disabled={!connected}>
          Start (Random)
        </button>
        <button onClick={onStartBot} className="btn-random" disabled={!connected}>
          Start (Bot)
        </button>
        <button
          onClick={onStartTrained}
          className="btn-ai"
          disabled={!connected || !hasModel}
          title={hasModel ? "" : "No trained model on the server"}
        >
          Start (AI)
        </button>
        <button onClick={onStop} disabled={!connected || !running}>Stop</button>
        <button onClick={onReset} disabled={!connected}>Reset</button>
        {models.length > 1 && (
          <select value={model ?? ""} onChange={(e) => onModelChange(e.target.value)}>
            {models.map((m) => (
              <option key={m.name} value={m.name}>{m.name}</option>
            ))}
          </select>
        )}
      </div>
      <div className="status-bar">
        <span className={connected ? "status ok" : "status bad"}>
          {connected ? "WS" : "OFF"}
        </span>
        <span className="policy-badge">{policy ?? "-"}</span>
      </div>
    </div>
  );
}
