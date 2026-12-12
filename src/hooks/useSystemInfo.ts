import { useEffect } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { useAppStore } from '../stores/appStore';

let systemInfoPollingStarted = false;
let pythonProbeStarted = false;

interface RawSystemInfo {
  total_ram: number;
  available_ram: number;
  used_ram: number;
  gpu_name: string | null;
  gpu_vram: number | null;
  os_name: string;
}

interface PythonBootstrapInfo {
  ready: boolean;
  path: string;
  message: string;
}

export function useSystemInfo() {
  const setSystemInfo = useAppStore((s) => s.setSystemInfo);

  useEffect(() => {
    if (!('__TAURI_INTERNALS__' in window)) return;
    if (!pythonProbeStarted) {
      pythonProbeStarted = true;
      invoke<PythonBootstrapInfo>('bootstrap_python_environment')
        .then((info) => {
          setSystemInfo({ pythonReady: info.ready });
        })
        .catch(() => {
          // Not in Tauri context
        });
    }

    let pending = false;
    async function load() {
      if (document.hidden || pending) return;
      pending = true;
      try {
        const raw = await invoke<RawSystemInfo>('get_system_info');
        setSystemInfo({
          totalRam: raw.total_ram,
          availableRam: raw.available_ram,
          usedRam: raw.used_ram,
          gpuName: raw.gpu_name,
          gpuVram: raw.gpu_vram,
          os: raw.os_name,
        });
      } catch {
        // Preserve the last measurement on transient native failures.
      } finally {
        pending = false;
      }
    }

    if (systemInfoPollingStarted) {
      return;
    }

    systemInfoPollingStarted = true;
    document.addEventListener("visibilitychange", load);
    void load();
    const id = window.setInterval(() => {
      void load();
    }, 5000);

    return () => {
      window.clearInterval(id);
      document.removeEventListener("visibilitychange", load);
      systemInfoPollingStarted = false;
    };
  }, [setSystemInfo]);
}
