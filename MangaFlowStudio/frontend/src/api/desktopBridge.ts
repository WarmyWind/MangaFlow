import type { ComicInspection, DesktopInfo, NovelInspection } from '../types/studio';

interface TauriInvokeFn {
  <T = unknown>(cmd: string, args?: Record<string, unknown>): Promise<T>;
}

function getTauriInvoke(): TauriInvokeFn | null {
  if (typeof window === 'undefined') return null;
  const w = window as unknown as {
    __TAURI_INTERNALS__?: { invoke?: TauriInvokeFn };
    __TAURI__?: { core?: { invoke?: TauriInvokeFn }; invoke?: TauriInvokeFn };
  };
  if (typeof w.__TAURI_INTERNALS__?.invoke === 'function') {
    return w.__TAURI_INTERNALS__.invoke.bind(w.__TAURI_INTERNALS__);
  }
  if (typeof w.__TAURI__?.core?.invoke === 'function') {
    return w.__TAURI__.core.invoke.bind(w.__TAURI__.core);
  }
  if (typeof w.__TAURI__?.invoke === 'function') {
    return w.__TAURI__.invoke.bind(w.__TAURI__);
  }
  return null;
}

export type DesktopRuntimeKind = 'tauri2' | 'pywebview' | 'browser';

export function getDesktopRuntime(): DesktopRuntimeKind {
  if (getTauriInvoke()) return 'tauri2';
  if (typeof window !== 'undefined' && Boolean(window.pywebview?.api)) return 'pywebview';
  return 'browser';
}

export function hasDesktopBridge(): boolean {
  return getDesktopRuntime() !== 'browser';
}

export async function getDesktopInfoSafe(): Promise<DesktopInfo | null> {
  const tauriInvoke = getTauriInvoke();
  if (tauriInvoke) {
    const fallback: DesktopInfo = {
      is_desktop: true,
      runtime: 'tauri2-webview2',
      studio: 'MangaFlowStudio',
      daemon_url: window.location.origin,
      ws_url: window.location.origin.replace(/^http/, 'ws') + '/ws/workbench',
      daemon_file: '',
      pid: 0,
      projects_dir: '',
      mcp_config_json: '',
      cli_example: '',
    };
    try {
      const info = await tauriInvoke<Partial<DesktopInfo>>('get_desktop_info');
      return { ...fallback, ...(info || {}), is_desktop: true };
    } catch {
      return fallback;
    }
  }
  if (typeof window !== 'undefined' && window.pywebview?.api) {
    try {
      return await window.pywebview.api.get_desktop_info();
    } catch {
      return null;
    }
  }
  return null;
}

export async function pickNovelFileNative(): Promise<NovelInspection | null> {
  const tauriInvoke = getTauriInvoke();
  if (tauriInvoke) {
    try {
      const raw = await tauriInvoke<NovelInspection | string | null>('pick_novel_file');
      if (!raw) return null;
      if (typeof raw === 'string') {
        // Fallback if Tauri returns plain path: inspect via HTTP endpoint
        const resp = await fetch('/api/workbench/source/inspect-novel', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ path: raw }),
        });
        if (resp.ok) return (await resp.json()) as NovelInspection;
        return null;
      }
      return raw;
    } catch {
      return null;
    }
  }
  if (typeof window !== 'undefined' && window.pywebview?.api?.pick_novel_file) {
    return await window.pywebview.api.pick_novel_file();
  }
  return null;
}

export async function pickComicFilesNative(): Promise<ComicInspection | null> {
  const tauriInvoke = getTauriInvoke();
  if (tauriInvoke) {
    try {
      const raw = await tauriInvoke<ComicInspection | string | string[] | null>('pick_comic_files');
      if (!raw) return null;
      if (typeof raw === 'string' || Array.isArray(raw)) {
        const resp = await fetch('/api/workbench/source/inspect-comic', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(Array.isArray(raw) ? { paths: raw } : { path: raw }),
        });
        if (resp.ok) return (await resp.json()) as ComicInspection;
        return null;
      }
      return raw;
    } catch {
      return null;
    }
  }
  if (typeof window !== 'undefined' && window.pywebview?.api?.pick_comic_files) {
    return await window.pywebview.api.pick_comic_files();
  }
  return null;
}

export async function pickStyleImagesNative(): Promise<string[]> {
  const tauriInvoke = getTauriInvoke();
  if (tauriInvoke) {
    try {
      const raw = await tauriInvoke<string[] | string | null>('pick_style_images');
      if (!raw) return [];
      return Array.isArray(raw) ? raw.filter(Boolean) : [raw];
    } catch {
      return [];
    }
  }
  if (typeof window !== 'undefined' && window.pywebview?.api?.pick_style_images) {
    const res = await window.pywebview.api.pick_style_images();
    return Array.isArray(res) ? res : [];
  }
  return [];
}

export async function pickBgmFileNative(): Promise<string | null> {
  const tauriInvoke = getTauriInvoke();
  if (tauriInvoke) {
    try {
      const raw = await tauriInvoke<string | { path?: string } | null>('pick_bgm_file');
      if (!raw) return null;
      if (typeof raw === 'string') return raw;
      return raw.path || null;
    } catch {
      return null;
    }
  }
  const pyApi = typeof window !== 'undefined' ? (window.pywebview?.api as unknown as {
    pick_bgm_file?: () => Promise<string | { path?: string } | null>;
  } | undefined) : undefined;
  if (pyApi?.pick_bgm_file) {
    try {
      const raw = await pyApi.pick_bgm_file();
      if (!raw) return null;
      return typeof raw === 'string' ? raw : raw.path || null;
    } catch {
      return null;
    }
  }
  return null;
}

export async function openInExplorerNative(
  targetPath: string,
): Promise<{ ok: boolean; path?: string; error?: string }> {
  if (!targetPath) return { ok: false, error: '路径为空' };
  const tauriInvoke = getTauriInvoke();
  if (tauriInvoke) {
    try {
      const res = await tauriInvoke<{ ok?: boolean; path?: string; error?: string } | boolean>(
        'open_in_explorer',
        { targetPath, target_path: targetPath, path: targetPath },
      );
      if (typeof res === 'boolean') return { ok: res, path: targetPath };
      return { ok: res?.ok !== false, path: res?.path || targetPath, error: res?.error };
    } catch (e) {
      return { ok: false, error: e instanceof Error ? e.message : String(e) };
    }
  }
  if (typeof window !== 'undefined' && window.pywebview?.api?.open_in_explorer) {
    try {
      return await window.pywebview.api.open_in_explorer(targetPath);
    } catch (e) {
      return { ok: false, error: e instanceof Error ? e.message : String(e) };
    }
  }
  return { ok: false, error: '当前为浏览器模式，请直接点击下载按钮保存到本地' };
}

export async function saveDataUrlNative(
  defaultName: string,
  dataUrl: string,
): Promise<{ saved: boolean; path?: string; cancelled?: boolean }> {
  const tauriInvoke = getTauriInvoke();
  if (tauriInvoke) {
    try {
      return await tauriInvoke<{ saved: boolean; path?: string; cancelled?: boolean }>(
        'save_data_url',
        { defaultName, dataUrl, default_name: defaultName, data_url: dataUrl },
      );
    } catch {
      return { saved: false };
    }
  }
  const pyApi =
    typeof window !== 'undefined'
      ? (window.pywebview?.api as unknown as {
          save_data_url?: (
            defaultName: string,
            dataUrl: string,
          ) => Promise<{ saved: boolean; path?: string; cancelled?: boolean }>;
        } | undefined)
      : undefined;
  if (pyApi?.save_data_url) {
    try {
      return await pyApi.save_data_url(defaultName, dataUrl);
    } catch {
      return { saved: false };
    }
  }
  return { saved: false };
}
