import { useEffect, useRef, useState } from 'react';
import type { StudioWsEvent } from '../types/studio';

export function useStudioWs(onEvent: (evt: StudioWsEvent) => void) {
  const [connected, setConnected] = useState(false);
  const [lastAiEventLabel, setLastAiEventLabel] = useState<string>('');
  const handlerRef = useRef(onEvent);
  handlerRef.current = onEvent;

  useEffect(() => {
    let closed = false;
    let ws: WebSocket | null = null;
    let reconnectTimer: number | null = null;
    let heartbeatTimer: number | null = null;

    const connect = () => {
      if (closed) return;
      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      const url = `${proto}//${window.location.host}/api/workbench/ws`;
      try {
        ws = new WebSocket(url);
      } catch {
        scheduleReconnect();
        return;
      }

      ws.onopen = () => {
        setConnected(true);
        if (heartbeatTimer) window.clearInterval(heartbeatTimer);
        heartbeatTimer = window.setInterval(() => {
          if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ type: 'ping' }));
          }
        }, 20000);
      };

      ws.onmessage = (ev) => {
        try {
          const parsed = JSON.parse(String(ev.data)) as StudioWsEvent;
          if (parsed.type === 'pong') return;
          if (parsed.origin === 'ai' || parsed.origin === 'cli') {
            setLastAiEventLabel(`${parsed.origin.toUpperCase()}: ${parsed.type}`);
          }
          handlerRef.current(parsed);
        } catch {
          // ignore malformed frames
        }
      };

      ws.onclose = () => {
        setConnected(false);
        if (heartbeatTimer) {
          window.clearInterval(heartbeatTimer);
          heartbeatTimer = null;
        }
        scheduleReconnect();
      };

      ws.onerror = () => {
        setConnected(false);
      };
    };

    const scheduleReconnect = () => {
      if (closed) return;
      if (reconnectTimer) window.clearTimeout(reconnectTimer);
      reconnectTimer = window.setTimeout(connect, 2200);
    };

    connect();

    return () => {
      closed = true;
      if (reconnectTimer) window.clearTimeout(reconnectTimer);
      if (heartbeatTimer) window.clearInterval(heartbeatTimer);
      if (ws) {
        try {
          ws.close();
        } catch {
          // ignore
        }
      }
    };
  }, []);

  return { connected, lastAiEventLabel };
}
