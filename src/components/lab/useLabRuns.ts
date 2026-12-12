import { useEffect, useState, useCallback } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { native, type Run, type Detail, type Metric } from "./labTypes";

const PAGE = 50;
function merge(prev: Run[], next: Run[]) {
  const byId = new Map(prev.map((row) => [row.id, row]));
  for (const row of next) byId.set(row.id, row);
  return Array.from(byId.values()).sort((a, b) => b.id.localeCompare(a.id));
}

export function useLabRuns(
  projectId: string,
  selected: string,
  onError: (s: string) => void,
) {
  const [runs, setRuns] = useState<Run[]>([]);
  const [limit, setLimit] = useState(PAGE);
  const [more, setMore] = useState(false);
  const [detail, setDetail] = useState<Detail | null>(null);
  const [revision, reload] = useState(0);
  const refresh = useCallback(() => reload((n) => n + 1), []);
  useEffect(() => {
    if (!native) return;
    const registration = listen<Run>("lab-status", () => refresh());
    registration.catch((e) => onError(String(e)));
    return () => {
      void registration.then((stop) => stop()).catch(() => {});
    };
  }, [refresh, onError]);
  useEffect(() => {
    if (!native) return;
    let live = true;
    async function load() {
      try {
        const rows: Run[] = [];
        for (let offset = 0; offset < limit; offset += 500) {
          const count = Math.min(limit - offset, 500);
          const page = await invoke<Run[]>("lab_runs", {
            projectId,
            limit: count,
            offset,
          });
          if (!live) return;
          rows.push(...page);
          if (page.length < count) break;
        }
        setRuns(rows);
        setMore(rows.length === limit);
      } catch (e) {
        if (live) onError(String(e));
      }
    }
    void load();
    return () => {
      live = false;
    };
  }, [limit, revision, onError, projectId]);

  useEffect(() => {
    if (!native || !selected) {
      setDetail(null);
      return;
    }
    let live = true;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let metricsOffset = 0;
    let series: Metric[] = [];
    let retries = 0;
    async function update() {
      try {
        const d = await invoke<Detail>("lab_run_detail", {
          id: selected,
          metricsOffset,
        });
        if (!live) return;
        retries = 0;
        if (d.metrics.length) series = series.concat(d.metrics);
        metricsOffset = d.metricsOffset;
        setDetail({ ...d, metrics: series });
        if (d.status?.status === "running") timer = setTimeout(update, 1500);
      } catch (e) {
        if (!live) return;
        // Files being finalized can be temporarily unavailable on Windows.
        if (++retries <= 2) timer = setTimeout(update, 500);
        else {
          setDetail(null);
          onError(String(e));
        }
      }
    }
    setDetail(null);
    void update();
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [selected, onError]);
  const current = detail?.status?.id === selected ? detail : null;
  return {
    runs: (current ? merge(runs, [current.status]) : runs).filter(
      (r) => (r.projectId || "default") === projectId,
    ),
    more,
    loadMore: () => setLimit((n) => n + PAGE),
    detail: current,
    refresh,
  };
}
