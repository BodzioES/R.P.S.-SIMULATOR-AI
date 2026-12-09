import { useCallback, useEffect, useRef, useState } from "react";

// Every connection = a separate simulation session on the server.
// Commands (start/stop/reset) go over the same WebSocket.
export function useWebSocket(url) {
  const [latest, setLatest] = useState(null);
  const [hello, setHello] = useState(null);
  const [error, setError] = useState(null);
  const [connected, setConnected] = useState(false);
  const historyRef = useRef([]);
  const wsRef = useRef(null);

  useEffect(() => {
    let stopped = false;
    let retry = 0;
    let timer = null;

    const connect = () => {
      const ws = new WebSocket(url);
      wsRef.current = ws;

      ws.onopen = () => {
        retry = 0;
        setConnected(true);
        setError(null);
      };
      ws.onclose = () => {
        setConnected(false);
        if (!stopped) {
          // reconnect with a growing delay (max 10 s)
          timer = setTimeout(connect, Math.min(10000, 500 * 2 ** retry++));
        }
      };
      ws.onmessage = (event) => {
        const msg = JSON.parse(event.data);
        if (msg.type === "hello") {
          setHello(msg);
        } else if (msg.type === "error") {
          setError(msg.message);
        } else if (msg.type === "state") {
          const last = historyRef.current[historyRef.current.length - 1];
          if (last && msg.step < last.step) historyRef.current = []; // new game
          if (!last || msg.step !== last.step) {
            historyRef.current = [
              ...historyRef.current.slice(-399),
              { step: msg.step, ...msg.populations },
            ];
          }
          setLatest(msg);
        }
      };
    };

    connect();
    return () => {
      stopped = true;
      clearTimeout(timer);
      wsRef.current?.close();
    };
  }, [url]);

  const send = useCallback((cmd) => {
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      setError(null);
      ws.send(JSON.stringify(cmd));
    }
  }, []);

  return { latest, hello, error, connected, historyRef, send };
}
