import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api";
import type { Topology, TopologyTraffic } from "../types";

const REFRESH_MIN_MS = 4000;
const REFRESH_FALLBACK_MS = 15000;
const TRAFFIC_POLL_MS = 2000;

/**
 * The stack's topology (services and nodes). Refetched when a telemetry push
 * arrives (pass its `ts`), at most every 4 s, with a 15 s timer as a fallback.
 */
export function useTopology(telemetryTs: number | undefined) {
  const [topo, setTopo] = useState<Topology | null>(null);
  const [error, setError] = useState<string | null>(null);
  const lastFetch = useRef(0);
  const inFlight = useRef(false);

  const reload = useCallback(async (force = false) => {
    const now = Date.now();
    if (inFlight.current || (!force && now - lastFetch.current < REFRESH_MIN_MS)) return;
    inFlight.current = true;
    lastFetch.current = now;
    try {
      setTopo(await api.getTopology());
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      inFlight.current = false;
    }
  }, []);

  useEffect(() => {
    void reload(false);
  }, [reload, telemetryTs]);
  useEffect(() => {
    void reload(true);
    const t = window.setInterval(() => void reload(false), REFRESH_FALLBACK_MS);
    return () => clearInterval(t);
  }, [reload]);

  return { topo, error, reload };
}

/** Live request traffic, polled every 2 s while mounted and the page is visible. */
export function useTopologyTraffic(): TopologyTraffic | null {
  const [traffic, setTraffic] = useState<TopologyTraffic | null>(null);
  useEffect(() => {
    let stopped = false;
    let busy = false;
    const poll = async () => {
      if (busy || document.visibilityState !== "visible") return;
      busy = true;
      try {
        const t = await api.getTopologyTraffic();
        if (!stopped) setTraffic(t);
      } catch {
        if (!stopped) setTraffic(null);
      } finally {
        busy = false;
      }
    };
    void poll();
    const t = window.setInterval(() => void poll(), TRAFFIC_POLL_MS);
    return () => {
      stopped = true;
      clearInterval(t);
    };
  }, []);
  return traffic;
}
