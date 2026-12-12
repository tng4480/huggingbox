import { useEffect } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import { useAppStore } from "../stores/appStore";

type Job = { id: string; status: string; action: string; projectId?:string; sweepId?:string };

export function useLabStatus() {
  useEffect(() => {
    if (!("__TAURI_INTERNALS__" in window)) return;
    let mounted = true;
    let generation = 0;
    let unlisten: UnlistenFn | undefined;
    let fallback: ReturnType<typeof setInterval> | undefined;
    let running: string | undefined;

    function update(job: Job | null) {
      if (!mounted) return;
      const active = job?.status === "running";
      // A late completion must not clear a newer job's status.
      if (!active && job && running && running !== job.id) return;
      running = active ? job.id : undefined;
      const label = active ? `Lab: ${job.action}…` : null;
      if (useAppStore.getState().labJobLabel !== label) {
        useAppStore.setState({ labJobLabel: label, labProject: active ? job.projectId ?? "default" : null, labSweep: !!job?.sweepId });
      }
    }

    async function refresh() {
      const request = ++generation;
      try {
        const active = await invoke<Job | null>("lab_active");
        if (request === generation) update(active);
      } catch {
        // The Lab surface displays detailed errors.
      }
    }

    async function subscribe() {
      try {
        const stop = await listen<Job>("lab-status", ({ payload }) => {
          generation++;
          update(payload);
        });
        if (!mounted) return stop();
        unlisten = stop;
      } catch {
        if (!mounted) return;
        fallback = setInterval(refresh, 3000);
      }
      await refresh();
    }

    void subscribe();
    window.addEventListener("focus", refresh);
    return () => {
      mounted = false;
      window.removeEventListener("focus", refresh);
      unlisten?.();
      clearInterval(fallback);
    };
  }, []);
}
