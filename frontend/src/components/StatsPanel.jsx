export default function StatsPanel({ snapshot }) {
  const step = snapshot?.step ?? 0;
  const pops = snapshot?.populations ?? {};
  const winner = snapshot?.winner;
  const done = snapshot?.done ?? false;
  const seconds = snapshot?.seconds ?? 0;
  const rock = pops.ROCK ?? 0;
  const paper = pops.PAPER ?? 0;
  const scissors = pops.SCISSORS ?? 0;
  const total = rock + paper + scissors || 1;

  const maxPop = Math.max(rock, paper, scissors);
  const dominant =
    maxPop === rock ? "ROCK" :
    maxPop === paper ? "PAPER" : "SCISSORS";
  const dominantPct = ((maxPop / total) * 100).toFixed(0);

  return (
    <div className="stats-panel">
      <h2>Stats</h2>

      <div className="step-counter">
        <span>Step: {step}</span>
        <span>Time: {seconds.toFixed(1)} s</span>
      </div>

      <div className="faction-counts">
        <div className="faction-count">
          <span className="faction-emoji">🪨</span>
          <span className="faction-name">Rock</span>
          <span className="faction-number rock">{rock}</span>
        </div>
        <div className="faction-count">
          <span className="faction-emoji">📄</span>
          <span className="faction-name">Paper</span>
          <span className="faction-number paper">{paper}</span>
        </div>
        <div className="faction-count">
          <span className="faction-emoji">✂️</span>
          <span className="faction-name">Scissors</span>
          <span className="faction-number scissors">{scissors}</span>
        </div>
      </div>

      <div className="dominance">
        {winner ? (
          <strong>{winner} wins in {seconds.toFixed(1)} s!</strong>
        ) : done ? (
          <strong>Time limit: no winner after {seconds.toFixed(1)} s</strong>
        ) : (
          <span>Dominant: <strong>{dominant}</strong> ({dominantPct}%)</span>
        )}
      </div>
    </div>
  );
}
