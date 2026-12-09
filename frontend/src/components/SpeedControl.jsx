const SPEEDS = [0.25, 0.5, 1, 2];

export default function SpeedControl({ speed, disabled, onChange }) {
  return (
    <div className="speed-control">
      <span className="speed-label">Speed</span>
      <div className="speed-buttons">
        {SPEEDS.map((s) => (
          <button
            key={s}
            className={s === speed ? "active" : ""}
            disabled={disabled}
            onClick={() => onChange(s)}
          >
            {s}×
          </button>
        ))}
      </div>
    </div>
  );
}
