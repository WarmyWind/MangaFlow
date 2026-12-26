// MangaFlowStudio 2.0 ("2100 Edition") Native Windows Desktop Shell
// (Tauri 2 + Native Windows 11 DWM Obsidian Optics + System Tray + Single-Instance Guard
//  + PyInstaller Standalone Python Core Daemon Sidecar).
//
// Architecture:
//   1. Single-Instance Guard (`Local\MangaFlowStudio_SingleInstance`): if already running,
//      immediately restores & focuses the existing window and exits cleanly (zero duplicate daemons).
//   2. Seamless Native Windows 11 DWM Optics (`DwmSetWindowAttribute`): applies Obsidian Dark
//      titlebar (`#080a10`), subtle dark border (`#1e2633`), crisp caption text, and exposes
//      `set_window_theme({ dark })` so Dark ("Spatial Obsidian") <-> Light ("Porcelain Daylight")
//      transitions smoothly without any white titlebar flash.
//   3. Native Windows System Tray with quick actions:
//      - 显示 MangaFlowStudio (restore & focus)
//      - 一键释放 GPU 显存 (`POST /api/workbench/vram/release`)
//      - 退出并清理显存 (graceful daemon shutdown + ComfyUI VRAM release + tree cleanup)
//   4. Opens native WebView2 window immediately on 2100 Quantum-Prism splash (`desktop/splash/index.html`)
//      with real 4-stage boot telemetry (`初始化本地内核 -> 载入统一指令总线 -> 激活零显存动态漫画引擎 -> 就绪`),
//      then fades smoothly into `http://127.0.0.1:<port>/?desktop=1&runtime=tauri2`.
//   5. Bulletproof VRAM & Zero-Orphan Exit:
//      HTTP `/api/workbench/daemon/shutdown` + fallback `/api/workbench/vram/release` ->
//      stdin `SHUTDOWN\n` + EOF (clean PyInstaller `%TEMP%\_MEI*` removal) ->
//      6s wait -> `taskkill /PID <pid> /T /F` -> Windows Job Object (`KILL_ON_JOB_CLOSE`).

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use base64::Engine;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::window::Color;
use tauri::{AppHandle, Manager, RunEvent, State, Url, WebviewWindow, WindowEvent};

#[cfg(windows)]
use std::os::windows::io::AsRawHandle;
#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

const APP_VERSION: &str = env!("CARGO_PKG_VERSION");

// ============================================================================
// Windows Native APIs: Job Object, DWM Titlebar Optics & Single-Instance Guard
// ============================================================================

#[cfg(windows)]
mod win_native {
    use std::ffi::c_void;
    use std::mem::{size_of, zeroed};
    use std::ptr::null_mut;

    pub type Handle = *mut c_void;
    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: u32 = 9;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;
    const ERROR_ALREADY_EXISTS: u32 = 183;
    const SW_RESTORE: i32 = 9;
    const SW_SHOW: i32 = 5;

    // Windows 11 / 10 DWM attributes (COLORREF layout is 0x00BBGGRR)
    const DWMWA_USE_IMMERSIVE_DARK_MODE_PRE20H1: u32 = 19;
    const DWMWA_USE_IMMERSIVE_DARK_MODE: u32 = 20;
    const DWMWA_WINDOW_CORNER_PREFERENCE: u32 = 33;
    const DWMWA_BORDER_COLOR: u32 = 34;
    const DWMWA_CAPTION_COLOR: u32 = 35;
    const DWMWA_TEXT_COLOR: u32 = 36;
    const DWMWCP_ROUND: u32 = 2;

    // Spatial Obsidian (#080a10, border #1e2633, text #e2e8f0) in COLORREF (0x00BBGGRR)
    const DARK_CAPTION_COLOR: u32 = 0x0010_0A08;
    const DARK_BORDER_COLOR: u32 = 0x0033_261E;
    const DARK_TEXT_COLOR: u32 = 0x00F0_E8E2;

    // Porcelain Daylight (#f8fafc, border #cbd5e1, text #0f172a) in COLORREF (0x00BBGGRR)
    const LIGHT_CAPTION_COLOR: u32 = 0x00FC_FAF8;
    const LIGHT_BORDER_COLOR: u32 = 0x00E1_D5CB;
    const LIGHT_TEXT_COLOR: u32 = 0x002A_170F;

    #[repr(C)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    #[repr(C)]
    struct JobObjectBasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    struct JobObjectExtendedLimitInformation {
        basic_limit_information: JobObjectBasicLimitInformation,
        io_info: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateJobObjectW(lp_job_attributes: *mut c_void, lp_name: *const u16) -> Handle;
        fn SetInformationJobObject(
            h_job: Handle,
            job_object_information_class: u32,
            lp_job_object_information: *const c_void,
            cb_job_object_information_length: u32,
        ) -> i32;
        fn AssignProcessToJobObject(h_job: Handle, h_process: Handle) -> i32;
        fn CloseHandle(h_object: Handle) -> i32;
        fn CreateMutexW(
            lp_mutex_attributes: *mut c_void,
            b_initial_owner: i32,
            lp_name: *const u16,
        ) -> Handle;
        fn GetLastError() -> u32;
    }

    #[link(name = "dwmapi", kind = "raw-dylib")]
    extern "system" {
        fn DwmSetWindowAttribute(
            hwnd: Handle,
            dw_attribute: u32,
            pv_attribute: *const c_void,
            cb_attribute: u32,
        ) -> i32;
    }

    #[link(name = "user32")]
    extern "system" {
        fn EnumWindows(
            lp_enum_func: extern "system" fn(Handle, isize) -> i32,
            l_param: isize,
        ) -> i32;
        fn GetWindowTextW(h_wnd: Handle, lp_string: *mut u16, n_max_count: i32) -> i32;
        fn IsIconic(h_wnd: Handle) -> i32;
        fn ShowWindow(h_wnd: Handle, n_cmd_show: i32) -> i32;
        fn SetForegroundWindow(h_wnd: Handle) -> i32;
    }

    pub struct JobGuard(Handle);

    unsafe impl Send for JobGuard {}
    unsafe impl Sync for JobGuard {}

    impl JobGuard {
        pub fn create_and_assign(process_handle: Handle) -> Option<Self> {
            unsafe {
                let job = CreateJobObjectW(null_mut(), std::ptr::null());
                if job.is_null() {
                    return None;
                }
                let mut info: JobObjectExtendedLimitInformation = zeroed();
                info.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                let ok = SetInformationJobObject(
                    job,
                    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                    (&info as *const JobObjectExtendedLimitInformation).cast::<c_void>(),
                    size_of::<JobObjectExtendedLimitInformation>() as u32,
                );
                if ok == 0 {
                    CloseHandle(job);
                    return None;
                }
                if AssignProcessToJobObject(job, process_handle) == 0 {
                    CloseHandle(job);
                    return None;
                }
                Some(Self(job))
            }
        }
    }

    impl Drop for JobGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    CloseHandle(self.0);
                }
                self.0 = null_mut();
            }
        }
    }

    /// Named Win32 mutex guaranteeing a single MangaFlowStudio desktop instance per user session.
    pub struct SingleInstanceGuard(Handle);

    impl SingleInstanceGuard {
        pub fn acquire_or_focus_existing() -> Option<Self> {
            let mut wide: Vec<u16> = "Local\\MangaFlowStudio_SingleInstance"
                .encode_utf16()
                .collect();
            wide.push(0);
            unsafe {
                let handle = CreateMutexW(null_mut(), 1, wide.as_ptr());
                if handle.is_null() {
                    // If mutex creation unexpectedly failed, allow launch rather than blocking the user
                    return Some(Self(null_mut()));
                }
                if GetLastError() == ERROR_ALREADY_EXISTS {
                    CloseHandle(handle);
                    focus_existing_studio_window();
                    return None;
                }
                Some(Self(handle))
            }
        }
    }

    impl Drop for SingleInstanceGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    CloseHandle(self.0);
                }
                self.0 = null_mut();
            }
        }
    }

    extern "system" fn enum_windows_focus_cb(hwnd: Handle, l_param: isize) -> i32 {
        let mut buf = [0u16; 256];
        let len = unsafe { GetWindowTextW(hwnd, buf.as_mut_ptr(), buf.len() as i32) };
        if len > 0 {
            let title = String::from_utf16_lossy(&buf[..len as usize]);
            if title.starts_with("MangaFlowStudio") {
                unsafe {
                    if IsIconic(hwnd) != 0 {
                        ShowWindow(hwnd, SW_RESTORE);
                    } else {
                        ShowWindow(hwnd, SW_SHOW);
                    }
                    SetForegroundWindow(hwnd);
                    let found_ptr = l_param as *mut bool;
                    if !found_ptr.is_null() {
                        *found_ptr = true;
                    }
                }
                return 0; // stop enumerating
            }
        }
        1
    }

    fn focus_existing_studio_window() {
        let mut found = false;
        unsafe {
            EnumWindows(enum_windows_focus_cb, (&mut found as *mut bool) as isize);
        }
    }

    /// Apply seamless Windows 11 DWM titlebar, border & text optics matching Spatial Obsidian or Porcelain Daylight.
    pub fn apply_dwm_window_theme(hwnd: Handle, dark: bool) {
        if hwnd.is_null() {
            return;
        }
        let use_dark: i32 = if dark { 1 } else { 0 };
        let caption_color: u32 = if dark {
            DARK_CAPTION_COLOR
        } else {
            LIGHT_CAPTION_COLOR
        };
        let border_color: u32 = if dark {
            DARK_BORDER_COLOR
        } else {
            LIGHT_BORDER_COLOR
        };
        let text_color: u32 = if dark {
            DARK_TEXT_COLOR
        } else {
            LIGHT_TEXT_COLOR
        };
        let corner_pref: u32 = DWMWCP_ROUND;

        unsafe {
            // Try official Windows 10 20H1+/Windows 11 dark mode attribute, plus 1903/1909 fallback
            let hr = DwmSetWindowAttribute(
                hwnd,
                DWMWA_USE_IMMERSIVE_DARK_MODE,
                (&use_dark as *const i32).cast::<c_void>(),
                size_of::<i32>() as u32,
            );
            if hr != 0 {
                let _ = DwmSetWindowAttribute(
                    hwnd,
                    DWMWA_USE_IMMERSIVE_DARK_MODE_PRE20H1,
                    (&use_dark as *const i32).cast::<c_void>(),
                    size_of::<i32>() as u32,
                );
            }

            // Windows 11 caption color, border color, title text color & crisp rounded corners
            // (Harmlessly returns E_INVALIDARG on Windows 10, safely ignored.)
            let _ = DwmSetWindowAttribute(
                hwnd,
                DWMWA_CAPTION_COLOR,
                (&caption_color as *const u32).cast::<c_void>(),
                size_of::<u32>() as u32,
            );
            let _ = DwmSetWindowAttribute(
                hwnd,
                DWMWA_BORDER_COLOR,
                (&border_color as *const u32).cast::<c_void>(),
                size_of::<u32>() as u32,
            );
            let _ = DwmSetWindowAttribute(
                hwnd,
                DWMWA_TEXT_COLOR,
                (&text_color as *const u32).cast::<c_void>(),
                size_of::<u32>() as u32,
            );
            let _ = DwmSetWindowAttribute(
                hwnd,
                DWMWA_WINDOW_CORNER_PREFERENCE,
                (&corner_pref as *const u32).cast::<c_void>(),
                size_of::<u32>() as u32,
            );
        }
    }
}

fn apply_native_window_theme(window: &WebviewWindow, dark: bool) {
    #[cfg(windows)]
    if let Ok(hwnd) = window.hwnd() {
        win_native::apply_dwm_window_theme(hwnd.0, dark);
    }
    let bg = if dark {
        Color(8, 10, 16, 255) // #080a10 Spatial Obsidian
    } else {
        Color(248, 250, 252, 255) // #f8fafc Porcelain Daylight
    };
    let _ = window.set_background_color(Some(bg));
}

fn reveal_main_window(app: &AppHandle) {
    if let Some(win) = app.get_webview_window("main") {
        let _ = win.unminimize();
        let _ = win.show();
        let _ = win.set_focus();
    }
}

// ============================================================================
// Daemon Lifecycle State & Sidecar Process Manager
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DaemonReadyInfo {
    pid: u32,
    host: String,
    port: u16,
    url: String,
    ws_url: String,
    token: String,
    #[serde(default)]
    projects_dir: String,
    #[serde(default)]
    comfy_url: String,
    #[serde(default)]
    mode: String,
    #[serde(default)]
    daemon_file: String,
    #[serde(default)]
    frozen: bool,
}

#[derive(Debug, Clone)]
struct SidecarLaunchSpec {
    program: PathBuf,
    args: Vec<String>,
    cwd: PathBuf,
    mode_label: String,
}

struct DaemonInner {
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    #[cfg(windows)]
    job: Option<win_native::JobGuard>,
    info: Option<DaemonReadyInfo>,
    sidecar_mode: String,
    sidecar_exe: String,
    studio_root: PathBuf,
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
}

struct DaemonManager {
    inner: Mutex<DaemonInner>,
    shutting_down: AtomicBool,
}

impl DaemonManager {
    fn new(studio_root: PathBuf) -> Self {
        Self {
            inner: Mutex::new(DaemonInner {
                child: None,
                stdin: None,
                #[cfg(windows)]
                job: None,
                info: None,
                sidecar_mode: "initializing".to_string(),
                sidecar_exe: String::new(),
                studio_root,
                stderr_tail: Arc::new(Mutex::new(VecDeque::with_capacity(64))),
            }),
            shutting_down: AtomicBool::new(false),
        }
    }

    fn current_info(&self) -> Option<DaemonReadyInfo> {
        self.inner.lock().ok().and_then(|g| g.info.clone())
    }

    fn stderr_snapshot(&self) -> String {
        if let Ok(g) = self.inner.lock() {
            if let Ok(buf) = g.stderr_tail.lock() {
                return buf.iter().cloned().collect::<Vec<_>>().join("\n");
            }
        }
        String::new()
    }

    fn trigger_vram_release(&self) -> Result<Value, String> {
        let info = self
            .current_info()
            .ok_or_else(|| "核心引擎尚未就绪".to_string())?;
        let base = info.url.trim_end_matches('/');
        let auth = format!("Bearer {}", info.token);
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_millis(800))
            .timeout_read(Duration::from_secs(4))
            .build();
        let resp = agent
            .post(&format!("{}/api/workbench/vram/release", base))
            .set("Authorization", &auth)
            .set("Content-Type", "application/json")
            .send_string("{}")
            .map_err(|e| e.to_string())?;
        resp.into_json::<Value>().map_err(|e| e.to_string())
    }

    fn shutdown(&self) {
        if self.shutting_down.swap(true, Ordering::SeqCst) {
            return;
        }

        let (info_opt, mut stdin_opt, mut child_opt) = {
            let Ok(mut guard) = self.inner.lock() else {
                return;
            };
            (guard.info.clone(), guard.stdin.take(), guard.child.take())
        };

        // Step 1: Best-effort graceful HTTP shutdown + GPU VRAM release on the local daemon
        if let Some(ref info) = info_opt {
            let base = info.url.trim_end_matches('/');
            let auth = format!("Bearer {}", info.token);
            let agent = ureq::AgentBuilder::new()
                .timeout_connect(Duration::from_millis(600))
                .timeout_read(Duration::from_millis(2500))
                .timeout_write(Duration::from_millis(800))
                .build();

            let shutdown_res = agent
                .post(&format!("{}/api/workbench/daemon/shutdown", base))
                .set("Authorization", &auth)
                .set("Content-Type", "application/json")
                .send_string("{}");

            // Fallback VRAM release if daemon doesn't expose /daemon/shutdown yet
            if shutdown_res.is_err() {
                let _ = agent
                    .post(&format!("{}/api/workbench/vram/release", base))
                    .set("Authorization", &auth)
                    .set("Content-Type", "application/json")
                    .send_string("{}");
            }
        }

        // Step 2: Send SHUTDOWN + EOF over sidecar stdin so PyInstaller worker stops cleanly
        // and the PyInstaller bootloader removes `%TEMP%\_MEI*`.
        if let Some(mut stdin) = stdin_opt.take() {
            let _ = stdin.write_all(b"SHUTDOWN\n");
            let _ = stdin.flush();
            drop(stdin);
        }

        // Step 3: Wait up to 6.0s for clean process exit (gives ComfyUI /free + PyInstaller _MEI cleanup time)
        if let Some(mut child) = child_opt.take() {
            let pid = child.id();
            let deadline = Instant::now() + Duration::from_secs(6);
            let mut exited = false;
            while Instant::now() < deadline {
                match child.try_wait() {
                    Ok(Some(_)) => {
                        exited = true;
                        break;
                    }
                    Ok(None) => thread::sleep(Duration::from_millis(80)),
                    Err(_) => break,
                }
            }

            // Step 4: Force-terminate entire process tree if still alive (zero orphans!)
            if !exited {
                kill_process_tree(pid);
                let _ = child.kill();
                let _ = child.wait();
            }
        }

        // Step 5: Release Windows Job Object handle (kernel guarantees full tree cleanup)
        #[cfg(windows)]
        if let Ok(mut guard) = self.inner.lock() {
            guard.job.take();
        }
    }
}

impl Drop for DaemonManager {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn kill_process_tree(pid: u32) {
    #[cfg(windows)]
    {
        let mut cmd = Command::new("taskkill");
        cmd.args(["/PID", &pid.to_string(), "/T", "/F"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW);
        let _ = cmd.status();
    }
    #[cfg(not(windows))]
    {
        let _ = pid;
    }
}

// ============================================================================
// Native Windows System Tray Setup
// ============================================================================

fn setup_system_tray(app: &tauri::App) -> tauri::Result<()> {
    let show_item = MenuItem::with_id(app, "tray_show", "显示 MangaFlowStudio", true, None::<&str>)?;
    let vram_item = MenuItem::with_id(app, "tray_release_vram", "一键释放 GPU 显存", true, None::<&str>)?;
    let sep_item = PredefinedMenuItem::separator(app)?;
    let quit_item = MenuItem::with_id(app, "tray_quit", "退出并清理显存", true, None::<&str>)?;

    let menu = Menu::with_items(app, &[&show_item, &vram_item, &sep_item, &quit_item])?;

    let mut builder = TrayIconBuilder::with_id("main-tray")
        .menu(&menu)
        .tooltip(format!("MangaFlowStudio v{} — 2100 Edition", APP_VERSION))
        .show_menu_on_left_click(false)
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            }
            | TrayIconEvent::DoubleClick {
                button: MouseButton::Left,
                ..
            } = event
            {
                reveal_main_window(tray.app_handle());
            }
        })
        .on_menu_event(|app_handle, event| match event.id.as_ref() {
            "tray_show" => {
                reveal_main_window(app_handle);
            }
            "tray_release_vram" => {
                let handle = app_handle.clone();
                let mgr = app_handle.state::<Arc<DaemonManager>>().inner().clone();
                thread::spawn(move || {
                    let tip = match mgr.trigger_vram_release() {
                        Ok(val) => {
                            let freed = val.get("freed_mib").and_then(|v| v.as_i64()).unwrap_or(0);
                            format!("MangaFlowStudio — 已释放 GPU 显存 ({} MiB)", freed)
                        }
                        Err(_) => format!("MangaFlowStudio v{} — 2100 Edition", APP_VERSION),
                    };
                    if let Some(tray) = handle.tray_by_id("main-tray") {
                        let _ = tray.set_tooltip(Some(tip));
                    }
                });
            }
            "tray_quit" => {
                let mgr = app_handle.state::<Arc<DaemonManager>>().inner().clone();
                mgr.shutdown();
                app_handle.exit(0);
            }
            _ => {}
        });

    if let Some(icon) = app.default_window_icon() {
        builder = builder.icon(icon.clone());
    }
    builder.build(app)?;
    Ok(())
}

// ============================================================================
// Sidecar Discovery, Startup Handshake & Health Check
// ============================================================================

fn daemon_json_path() -> PathBuf {
    let home = std::env::var("USERPROFILE")
        .or_else(|_| std::env::var("HOME"))
        .unwrap_or_else(|_| ".".into());
    PathBuf::from(home).join(".mangaflow").join("daemon.json")
}

fn detect_studio_root() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            // Dev mode: <studio>/src-tauri/target/(debug|release)/app.exe
            for anc in dir.ancestors() {
                if anc.join("mangaflow_studio_core").is_dir() {
                    return anc.to_path_buf();
                }
            }
            return dir.to_path_buf();
        }
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn resolve_sidecar_launch(studio_root: &Path) -> Result<SidecarLaunchSpec, String> {
    let base_args = vec![
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        "0".to_string(),
        "--mode".to_string(),
        "desktop".to_string(),
        "--stdout-ready-json".to_string(),
    ];

    // 0. Explicit override for automated smoke testing / power users
    if let Ok(explicit) = std::env::var("MANGAFLOW_DAEMON_BIN") {
        let p = PathBuf::from(explicit.trim());
        if p.is_file() {
            let cwd = p.parent().unwrap_or(studio_root).to_path_buf();
            return Ok(SidecarLaunchSpec {
                program: p,
                args: base_args,
                cwd,
                mode_label: "bundled-override".to_string(),
            });
        }
    }

    // 1. Bundled PyInstaller sidecar placed alongside MangaFlowStudio.exe by Tauri externalBin
    let mut bundled_candidates: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            bundled_candidates.push(exe_dir.join("mangaflow-daemon.exe"));
            bundled_candidates.push(exe_dir.join("mangaflow-daemon-x86_64-pc-windows-msvc.exe"));
            bundled_candidates.push(exe_dir.join("mangaflow-daemon-x86_64-pc-windows-gnu.exe"));
            bundled_candidates.push(exe_dir.join("binaries").join("mangaflow-daemon.exe"));
        }
    }

    // In release builds (or when forced), prefer bundled sidecar
    let prefer_dev_venv = cfg!(debug_assertions)
        && std::env::var("MANGAFLOW_FORCE_BUNDLED_SIDECAR")
            .map(|v| v != "1")
            .unwrap_or(true);

    if !prefer_dev_venv {
        for cand in &bundled_candidates {
            if cand.is_file() {
                let cwd = cand.parent().unwrap_or(studio_root).to_path_buf();
                return Ok(SidecarLaunchSpec {
                    program: cand.clone(),
                    args: base_args,
                    cwd,
                    mode_label: "bundled-sidecar".to_string(),
                });
            }
        }
    }

    // 2. Dev mode fallback: `.venv/Scripts/python.exe` running `desktop/sidecar_main.py` or `-m mangaflow_studio_core.daemon`
    let venv_py = studio_root.join(".venv").join("Scripts").join("python.exe");
    if venv_py.is_file() {
        let sidecar_script = studio_root.join("desktop").join("sidecar_main.py");
        let mut args = if sidecar_script.is_file() {
            vec![sidecar_script.to_string_lossy().to_string()]
        } else {
            vec!["-m".to_string(), "mangaflow_studio_core.daemon".to_string()]
        };
        args.extend(base_args.clone());
        return Ok(SidecarLaunchSpec {
            program: venv_py,
            args,
            cwd: studio_root.to_path_buf(),
            mode_label: "dev-venv".to_string(),
        });
    }

    // 3. Last-chance check for bundled sidecar even in debug builds
    for cand in &bundled_candidates {
        if cand.is_file() {
            let cwd = cand.parent().unwrap_or(studio_root).to_path_buf();
            return Ok(SidecarLaunchSpec {
                program: cand.clone(),
                args: base_args,
                cwd,
                mode_label: "bundled-sidecar".to_string(),
            });
        }
    }

    let manifest_bin = studio_root
        .join("src-tauri")
        .join("binaries")
        .join("mangaflow-daemon-x86_64-pc-windows-msvc.exe");
    if manifest_bin.is_file() {
        return Ok(SidecarLaunchSpec {
            program: manifest_bin,
            args: base_args,
            cwd: studio_root.to_path_buf(),
            mode_label: "bundled-sidecar".to_string(),
        });
    }

    Err(format!(
        "无法定位 MangaFlowStudio 本地引擎 (mangaflow-daemon.exe 或 .venv)。搜索目录: {}",
        studio_root.display()
    ))
}

fn wait_for_health(info: &DaemonReadyInfo, timeout: Duration) -> Result<(), String> {
    let base = info.url.trim_end_matches('/');
    let health_url = format!("{}/api/workbench/health", base);
    let ping_url = format!("{}/api/workbench/daemon/ping", base);
    let auth = format!("Bearer {}", info.token);

    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_millis(800))
        .timeout_read(Duration::from_millis(1500))
        .build();

    let deadline = Instant::now() + timeout;
    let mut last_err = String::from("no response yet");

    while Instant::now() < deadline {
        match agent.get(&health_url).call() {
            Ok(resp) if resp.status() == 200 => return Ok(()),
            Ok(resp) if resp.status() == 404 => {
                if let Ok(ping_resp) = agent.get(&ping_url).set("Authorization", &auth).call() {
                    if ping_resp.status() == 200 {
                        return Ok(());
                    }
                }
            }
            Ok(resp) => {
                last_err = format!("HTTP {}", resp.status());
            }
            Err(ureq::Error::Status(404, _)) => {
                if let Ok(ping_resp) = agent.get(&ping_url).set("Authorization", &auth).call() {
                    if ping_resp.status() == 200 {
                        return Ok(());
                    }
                }
            }
            Err(e) => {
                last_err = e.to_string();
            }
        }
        thread::sleep(Duration::from_millis(150));
    }

    Err(format!(
        "本地引擎健康检查超时 ({}): {}",
        health_url, last_err
    ))
}

fn try_read_daemon_json(expected_pid: u32) -> Option<DaemonReadyInfo> {
    let path = daemon_json_path();
    let txt = fs::read_to_string(&path).ok()?;
    let val: Value = serde_json::from_str(&txt).ok()?;
    let pid = val.get("pid").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
    let _ = expected_pid;
    let url = val.get("url")?.as_str()?.to_string();
    let port = val.get("port")?.as_u64()? as u16;
    if port == 0 {
        return None;
    }
    Some(DaemonReadyInfo {
        pid,
        host: val
            .get("host")
            .and_then(|v| v.as_str())
            .unwrap_or("127.0.0.1")
            .to_string(),
        port,
        ws_url: val
            .get("ws_url")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("ws://127.0.0.1:{}/api/workbench/ws", port)),
        url,
        token: val
            .get("token")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string(),
        projects_dir: val
            .get("projects_dir")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string(),
        comfy_url: val
            .get("comfy_url")
            .and_then(|v| v.as_str())
            .unwrap_or("http://127.0.0.1:8088")
            .to_string(),
        mode: val
            .get("mode")
            .and_then(|v| v.as_str())
            .unwrap_or("desktop")
            .to_string(),
        daemon_file: path.to_string_lossy().to_string(),
        frozen: false,
    })
}

fn update_splash_stage(app: &AppHandle, stage: u8, message: &str) {
    if let Some(win) = app.get_webview_window("main") {
        let escaped = serde_json::to_string(message).unwrap_or_else(|_| "\"\"".to_string());
        let _ = win.eval(&format!(
            "window.__MF_SET_STAGE__ ? window.__MF_SET_STAGE__({}, {}) : (window.__MF_SET_STATUS__ && window.__MF_SET_STATUS__({}));",
            stage, escaped, escaped
        ));
    }
}

fn fade_out_splash(app: &AppHandle) {
    if let Some(win) = app.get_webview_window("main") {
        let _ = win.eval("window.__MF_FADE_OUT__ && window.__MF_FADE_OUT__();");
    }
    thread::sleep(Duration::from_millis(210));
}

fn show_splash_error(app: &AppHandle, title: &str, detail: &str) {
    if let Some(win) = app.get_webview_window("main") {
        let t = serde_json::to_string(title).unwrap_or_else(|_| "\"Startup Error\"".to_string());
        let d = serde_json::to_string(detail).unwrap_or_else(|_| "\"\"".to_string());
        let _ = win.eval(&format!(
            "window.__MF_SHOW_ERROR__ && window.__MF_SHOW_ERROR__({}, {});",
            t, d
        ));
    }
}

fn bootstrap_sidecar_and_navigate(app: AppHandle) {
    let manager = app.state::<Arc<DaemonManager>>().inner().clone();
    let studio_root = {
        manager
            .inner
            .lock()
            .map(|g| g.studio_root.clone())
            .unwrap_or_else(|_| detect_studio_root())
    };

    let spec = match resolve_sidecar_launch(&studio_root) {
        Ok(s) => s,
        Err(err) => {
            show_splash_error(&app, "无法定位 MangaFlowStudio 本地核心引擎", &err);
            return;
        }
    };

    update_splash_stage(
        &app,
        0,
        if spec.mode_label.starts_with("bundled") {
            "正在初始化独立版 MangaFlow 本地核心引擎…"
        } else {
            "正在初始化本地开发核心引擎…"
        },
    );

    // Clear stale discovery file before launching so fallback polling never picks up a dead port
    let _ = fs::remove_file(daemon_json_path());

    let mut cmd = Command::new(&spec.program);
    cmd.args(&spec.args)
        .current_dir(&spec.cwd)
        .env("PYTHONUTF8", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(err) => {
            show_splash_error(
                &app,
                "启动核心引擎进程失败",
                &format!("可执行文件: {}\n错误: {}", spec.program.display(), err),
            );
            return;
        }
    };

    let child_pid = child.id();
    let child_stdin = child.stdin.take();
    let child_stdout = child.stdout.take();
    let child_stderr = child.stderr.take();

    #[cfg(windows)]
    let job_guard = win_native::JobGuard::create_and_assign(child.as_raw_handle());

    let stderr_tail = {
        let mut guard = manager.inner.lock().unwrap();
        guard.child = Some(child);
        guard.stdin = child_stdin;
        #[cfg(windows)]
        {
            guard.job = job_guard;
        }
        guard.sidecar_mode = spec.mode_label.clone();
        guard.sidecar_exe = spec.program.to_string_lossy().to_string();
        guard.stderr_tail.clone()
    };

    // Drain stderr continuously so pipe never blocks, keeping last 50 lines for error diagnostics
    if let Some(stderr) = child_stderr {
        let tail_ref = stderr_tail.clone();
        thread::spawn(move || {
            let reader = BufReader::new(stderr);
            for line in reader.lines().map_while(Result::ok) {
                if let Ok(mut buf) = tail_ref.lock() {
                    if buf.len() >= 50 {
                        buf.pop_front();
                    }
                    buf.push_back(line);
                }
            }
        });
    }

    // Read stdout continuously watching for `MANGAFLOW_DAEMON_READY:{json}`
    let ready_slot: Arc<Mutex<Option<DaemonReadyInfo>>> = Arc::new(Mutex::new(None));
    if let Some(stdout) = child_stdout {
        let slot_ref = ready_slot.clone();
        let tail_ref = stderr_tail.clone();
        thread::spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines().map_while(Result::ok) {
                if let Some(json_part) = line.strip_prefix("MANGAFLOW_DAEMON_READY:") {
                    if let Ok(parsed) = serde_json::from_str::<DaemonReadyInfo>(json_part.trim()) {
                        if let Ok(mut slot) = slot_ref.lock() {
                            *slot = Some(parsed);
                        }
                        continue;
                    }
                }
                if let Ok(mut buf) = tail_ref.lock() {
                    if buf.len() >= 50 {
                        buf.pop_front();
                    }
                    buf.push_back(line);
                }
            }
        });
    }

    // Advance telemetry stage 1 while sidecar initializes Command Bus
    let start_instant = Instant::now();
    let mut stage1_notified = false;
    let deadline = Instant::now() + Duration::from_secs(40);
    let mut ready_info: Option<DaemonReadyInfo> = None;

    while Instant::now() < deadline {
        if manager.shutting_down.load(Ordering::SeqCst) {
            return;
        }
        if !stage1_notified && start_instant.elapsed() >= Duration::from_millis(900) {
            stage1_notified = true;
            update_splash_stage(&app, 1, "正在载入统一指令总线 (87+ AI 创作工具) 与字体库…");
        }
        if let Ok(slot) = ready_slot.lock() {
            if let Some(info) = slot.clone() {
                ready_info = Some(info);
                break;
            }
        }
        if let Some(info) = try_read_daemon_json(child_pid) {
            ready_info = Some(info);
            break;
        }
        if let Ok(mut guard) = manager.inner.lock() {
            if let Some(ref mut ch) = guard.child {
                if let Ok(Some(status)) = ch.try_wait() {
                    let logs = manager.stderr_snapshot();
                    show_splash_error(
                        &app,
                        &format!("核心引擎意外退出 (code: {:?})", status.code()),
                        &format!(
                            "启动程序: {}\n\n日志输出:\n{}",
                            spec.program.display(),
                            if logs.is_empty() { "(无输出)" } else { &logs }
                        ),
                    );
                    return;
                }
            }
        }
        thread::sleep(Duration::from_millis(120));
    }

    let Some(info) = ready_info else {
        let logs = manager.stderr_snapshot();
        show_splash_error(
            &app,
            "等待核心引擎启动超时 (40s)",
            &format!(
                "启动程序: {}\n\n最近日志:\n{}",
                spec.program.display(),
                if logs.is_empty() { "(无输出)" } else { &logs }
            ),
        );
        return;
    };

    if let Ok(mut guard) = manager.inner.lock() {
        guard.info = Some(info.clone());
    }

    update_splash_stage(
        &app,
        2,
        &format!(
            "正在激活零显存动态漫画引擎与健康检测 (127.0.0.1:{})…",
            info.port
        ),
    );

    if let Err(err) = wait_for_health(&info, Duration::from_secs(15)) {
        let logs = manager.stderr_snapshot();
        show_splash_error(
            &app,
            "核心引擎健康检查失败",
            &format!("{}\n\n最近日志:\n{}", err, logs),
        );
        return;
    }

    fade_out_splash(&app);

    let target_str = format!(
        "{}/?desktop=1&runtime=tauri2",
        info.url.trim_end_matches('/')
    );
    match Url::parse(&target_str) {
        Ok(parsed_url) => {
            if let Some(win) = app.get_webview_window("main") {
                if let Err(err) = win.navigate(parsed_url) {
                    show_splash_error(
                        &app,
                        "加载工作台页面失败",
                        &format!("URL: {}\n错误: {}", target_str, err),
                    );
                }
            }
        }
        Err(err) => {
            show_splash_error(&app, "无效的本地服务地址", &format!("{}: {}", target_str, err));
        }
    }
}

// ============================================================================
// Helper: Multipart Upload to Local Loopback Daemon
// ============================================================================

fn upload_files_to_daemon(
    info: &DaemonReadyInfo,
    category: &str,
    files: &[PathBuf],
) -> Result<Value, String> {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let boundary = format!("----MangaFlowTauriBoundary{}", ts);
    let mut body: Vec<u8> = Vec::new();

    body.extend_from_slice(
        format!(
            "--{}\r\nContent-Disposition: form-data; name=\"category\"\r\n\r\n{}\r\n",
            boundary, category
        )
        .as_bytes(),
    );

    for path in files {
        let fname = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("upload.bin")
            .replace('"', "_");
        let bytes = fs::read(path)
            .map_err(|e| format!("读取所选文件失败 ({}): {}", path.display(), e))?;
        body.extend_from_slice(
            format!(
                "--{}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{}\"\r\nContent-Type: application/octet-stream\r\n\r\n",
                boundary, fname
            )
            .as_bytes(),
        );
        body.extend_from_slice(&bytes);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{}--\r\n", boundary).as_bytes());

    let url = format!(
        "{}/api/workbench/uploads?category={}",
        info.url.trim_end_matches('/'),
        category
    );
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(3))
        .timeout_read(Duration::from_secs(60))
        .build();

    let resp = agent
        .post(&url)
        .set("Authorization", &format!("Bearer {}", info.token))
        .set(
            "Content-Type",
            &format!("multipart/form-data; boundary={}", boundary),
        )
        .send_bytes(&body)
        .map_err(|e| format!("上传至本地引擎失败: {}", e))?;

    resp.into_json::<Value>()
        .map_err(|e| format!("解析本地引擎响应失败: {}", e))
}

// ============================================================================
// Native Desktop Bridge Commands (Exposed to Frontend via Tauri 2 Invoke)
// ============================================================================

#[tauri::command(rename_all = "snake_case")]
#[allow(non_snake_case)]
fn set_window_theme(
    window: WebviewWindow,
    dark: Option<bool>,
    is_dark: Option<bool>,
    isDark: Option<bool>,
    theme: Option<String>,
) -> Value {
    let resolved_dark = dark
        .or(is_dark)
        .or(isDark)
        .or_else(|| {
            theme.map(|t| {
                let low = t.trim().to_ascii_lowercase();
                low != "light" && low != "daylight" && low != "porcelain"
            })
        })
        .unwrap_or(true);

    apply_native_window_theme(&window, resolved_dark);
    json!({
        "ok": true,
        "dark": resolved_dark,
        "caption_hex": if resolved_dark { "#080a10" } else { "#f8fafc" },
        "border_hex": if resolved_dark { "#1e2633" } else { "#cbd5e1" },
    })
}

#[tauri::command]
fn get_desktop_info(state: State<'_, Arc<DaemonManager>>) -> Result<Value, String> {
    let guard = state
        .inner
        .lock()
        .map_err(|_| "Daemon state lock poisoned".to_string())?;
    let info = guard
        .info
        .clone()
        .ok_or_else(|| "Local daemon not ready yet".to_string())?;

    let is_bundled = guard.sidecar_mode.starts_with("bundled");
    let mcp_cfg = if is_bundled && !guard.sidecar_exe.is_empty() {
        json!({
            "mcpServers": {
                "mangaflow-studio": {
                    "command": guard.sidecar_exe,
                    "args": ["--mcp"]
                }
            }
        })
    } else {
        let root_str = guard.studio_root.to_string_lossy().to_string();
        json!({
            "mcpServers": {
                "mangaflow-studio": {
                    "command": "uv",
                    "args": [
                        "run",
                        "--project",
                        root_str,
                        "python",
                        "-m",
                        "mangaflow_studio_core.mcp_server"
                    ],
                    "cwd": guard.studio_root.to_string_lossy().to_string(),
                    "env": {
                        "PYTHONPATH": guard.studio_root.to_string_lossy().to_string()
                    }
                }
            }
        })
    };

    let cli_example = if is_bundled && !guard.sidecar_exe.is_empty() {
        format!("\"{}\" --ctl project_list", guard.sidecar_exe)
    } else {
        format!(
            "uv run --project \"{}\" python -m mangaflow_studio_core.ctl project_list",
            guard.studio_root.display()
        )
    };

    Ok(json!({
        "is_desktop": true,
        "runtime": "tauri2-webview2",
        "studio": "MangaFlowStudio",
        "version": APP_VERSION,
        "edition": "2100",
        "supports_window_theme": true,
        "supports_tray": true,
        "daemon_url": info.url,
        "ws_url": info.ws_url,
        "daemon_file": if info.daemon_file.is_empty() {
            daemon_json_path().to_string_lossy().to_string()
        } else {
            info.daemon_file
        },
        "pid": info.pid,
        "projects_dir": info.projects_dir,
        "sidecar_mode": guard.sidecar_mode,
        "mcp_config_json": serde_json::to_string_pretty(&mcp_cfg).unwrap_or_default(),
        "cli_example": cli_example,
    }))
}

#[tauri::command(rename_all = "snake_case")]
#[allow(non_snake_case)]
fn open_in_explorer(
    target_path: Option<String>,
    targetPath: Option<String>,
    path: Option<String>,
) -> Value {
    let raw = target_path
        .or(targetPath)
        .or(path)
        .unwrap_or_default()
        .trim()
        .to_string();
    if raw.is_empty() {
        return json!({ "ok": false, "error": "Target path is empty" });
    }
    let p = PathBuf::from(&raw);
    if !p.exists() {
        return json!({ "ok": false, "error": format!("Path not found: {}", p.display()) });
    }
    let resolved = fs::canonicalize(&p).unwrap_or(p);
    let clean_str = resolved
        .to_string_lossy()
        .trim_start_matches(r"\\?\")
        .to_string();
    let clean_path = PathBuf::from(&clean_str);

    #[cfg(windows)]
    {
        let mut cmd = Command::new("explorer");
        if clean_path.is_file() {
            cmd.args(["/select,", &clean_str]);
        } else {
            cmd.arg(&clean_str);
        }
        match cmd.spawn() {
            Ok(_) => json!({ "ok": true, "path": clean_str }),
            Err(e) => json!({ "ok": false, "error": e.to_string() }),
        }
    }
    #[cfg(not(windows))]
    {
        let _ = clean_path;
        json!({ "ok": false, "error": "Unsupported OS" })
    }
}

#[tauri::command]
fn pick_novel_file(state: State<'_, Arc<DaemonManager>>) -> Result<Option<Value>, String> {
    let picked = rfd::FileDialog::new()
        .set_title("选择小说文本文件 (.txt / .md)")
        .add_filter("小说文本 (*.txt, *.md)", &["txt", "md"])
        .add_filter("所有文件 (*.*)", &["*"])
        .pick_file();

    let Some(path) = picked else {
        return Ok(None);
    };

    if let Some(info) = state.current_info() {
        if let Ok(uploaded) = upload_files_to_daemon(&info, "novel", &[path.clone()]) {
            if let Some(inspection) = uploaded.get("inspection") {
                return Ok(Some(inspection.clone()));
            }
        }
    }

    let text = fs::read_to_string(&path).unwrap_or_default();
    let excerpt: String = text.chars().take(400).collect();
    let full_text: String = text.chars().take(60000).collect();
    Ok(Some(json!({
        "kind": "novel",
        "path": path.to_string_lossy(),
        "name": path.file_name().and_then(|n| n.to_str()).unwrap_or("novel.txt"),
        "total_chars": text.chars().count(),
        "chapter_count": 0,
        "chapters": [],
        "excerpt": excerpt,
        "full_text": full_text,
    })))
}

#[tauri::command]
fn pick_comic_files(state: State<'_, Arc<DaemonManager>>) -> Result<Option<Value>, String> {
    let picked = rfd::FileDialog::new()
        .set_title("选择参考漫画文件或图片")
        .add_filter(
            "漫画 / 图片 (*.pdf, *.mobi, *.cbz, *.epub, *.zip, *.png, *.jpg, *.webp)",
            &["pdf", "mobi", "cbz", "epub", "zip", "png", "jpg", "jpeg", "webp"],
        )
        .add_filter("所有文件 (*.*)", &["*"])
        .pick_files();

    let Some(paths) = picked else {
        return Ok(None);
    };
    if paths.is_empty() {
        return Ok(None);
    }

    if let Some(info) = state.current_info() {
        if let Ok(uploaded) = upload_files_to_daemon(&info, "comic", &paths) {
            if let Some(inspection) = uploaded.get("inspection") {
                return Ok(Some(inspection.clone()));
            }
        }
    }

    let first = &paths[0];
    let str_paths: Vec<String> = paths
        .iter()
        .map(|p| p.to_string_lossy().to_string())
        .collect();
    Ok(Some(json!({
        "kind": if paths.len() > 1 { "comic_images" } else { "comic" },
        "path": first.to_string_lossy(),
        "paths": str_paths,
        "name": first.file_name().and_then(|n| n.to_str()).unwrap_or("comic"),
        "page_count": paths.len(),
        "format": first.extension().and_then(|e| e.to_str()).unwrap_or(""),
    })))
}

#[tauri::command]
fn pick_style_images(state: State<'_, Arc<DaemonManager>>) -> Result<Vec<String>, String> {
    let picked = rfd::FileDialog::new()
        .set_title("选择画风参考图（最多 3 张）")
        .add_filter("图片 (*.png, *.jpg, *.jpeg, *.webp)", &["png", "jpg", "jpeg", "webp"])
        .pick_files();

    let Some(mut paths) = picked else {
        return Ok(Vec::new());
    };
    paths.truncate(3);
    if paths.is_empty() {
        return Ok(Vec::new());
    }

    if let Some(info) = state.current_info() {
        if let Ok(uploaded) = upload_files_to_daemon(&info, "reference", &paths) {
            if let Some(arr) = uploaded.get("files").and_then(|v| v.as_array()) {
                let saved: Vec<String> = arr
                    .iter()
                    .filter_map(|item| item.get("path").and_then(|p| p.as_str()))
                    .map(|s| s.to_string())
                    .take(3)
                    .collect();
                if !saved.is_empty() {
                    return Ok(saved);
                }
            }
        }
    }

    Ok(paths
        .into_iter()
        .map(|p| p.to_string_lossy().to_string())
        .collect())
}

#[tauri::command]
fn pick_bgm_file() -> Option<Value> {
    let picked = rfd::FileDialog::new()
        .set_title("选择动态漫画背景音乐 (BGM)")
        .add_filter(
            "音频文件 (*.mp3, *.wav, *.m4a, *.aac, *.ogg, *.flac)",
            &["mp3", "wav", "m4a", "aac", "ogg", "flac"],
        )
        .add_filter("所有文件 (*.*)", &["*"])
        .pick_file()?;

    let size_bytes = fs::metadata(&picked).map(|m| m.len()).unwrap_or(0);
    let name = picked
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("bgm.mp3")
        .to_string();

    Some(json!({
        "path": picked.to_string_lossy().to_string(),
        "name": name,
        "size_bytes": size_bytes,
    }))
}

#[tauri::command(rename_all = "snake_case")]
#[allow(non_snake_case)]
fn save_data_url(
    state: State<'_, Arc<DaemonManager>>,
    default_name: Option<String>,
    defaultName: Option<String>,
    data_url: Option<String>,
    dataUrl: Option<String>,
) -> Value {
    let fname = default_name
        .or(defaultName)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "manga_page.png".to_string());
    let raw_data = data_url.or(dataUrl).unwrap_or_default();
    if raw_data.is_empty() {
        return json!({ "saved": false, "error": "Empty data URL" });
    }

    let mut dialog = rfd::FileDialog::new()
        .set_title("保存漫画页面")
        .set_file_name(&fname)
        .add_filter("PNG 图片 (*.png)", &["png"])
        .add_filter("所有文件 (*.*)", &["*"]);

    if let Some(info) = state.current_info() {
        let proj = PathBuf::from(&info.projects_dir);
        if proj.is_dir() {
            dialog = dialog.set_directory(proj);
        }
    }

    let Some(dest) = dialog.save_file() else {
        return json!({ "saved": false, "cancelled": true });
    };

    let b64_payload = raw_data
        .split_once(',')
        .map(|(_, rhs)| rhs)
        .unwrap_or(&raw_data)
        .trim();

    let decoded = match base64::engine::general_purpose::STANDARD.decode(b64_payload) {
        Ok(b) => b,
        Err(e) => return json!({ "saved": false, "error": format!("Base64 解码失败: {}", e) }),
    };

    match fs::write(&dest, &decoded) {
        Ok(_) => json!({ "saved": true, "path": dest.to_string_lossy().to_string() }),
        Err(e) => json!({ "saved": false, "error": format!("保存文件失败: {}", e) }),
    }
}

// ============================================================================
// Tauri Application Entrypoint
// ============================================================================

fn main() {
    // Enforce single-instance per Windows user session (focuses existing window if already open)
    #[cfg(windows)]
    let _single_instance_guard = match win_native::SingleInstanceGuard::acquire_or_focus_existing() {
        Some(g) => g,
        None => return,
    };

    let studio_root = detect_studio_root();
    let daemon_manager = Arc::new(DaemonManager::new(studio_root));
    let manager_for_events = daemon_manager.clone();

    let app = tauri::Builder::default()
        .manage(daemon_manager)
        .invoke_handler(tauri::generate_handler![
            set_window_theme,
            get_desktop_info,
            open_in_explorer,
            pick_novel_file,
            pick_comic_files,
            pick_style_images,
            pick_bgm_file,
            save_data_url,
        ])
        .setup(|app| {
            // Apply Windows 11 Spatial Obsidian titlebar & border optics immediately on launch
            if let Some(win) = app.get_webview_window("main") {
                apply_native_window_theme(&win, true);
            }

            // Register native Windows System Tray (best-effort so startup never aborts on restricted sessions)
            let _ = setup_system_tray(app);

            let handle = app.handle().clone();
            thread::spawn(move || {
                bootstrap_sidecar_and_navigate(handle);
            });
            Ok(())
        })
        .on_window_event(|window, event| {
            if let WindowEvent::Destroyed = event {
                if window.label() == "main" {
                    if let Some(mgr) = window.try_state::<Arc<DaemonManager>>() {
                        mgr.shutdown();
                    }
                }
            }
        })
        .build(tauri::generate_context!())
        .expect("error while building MangaFlowStudio 2.0 Tauri desktop application");

    app.run(move |_app_handle, event| {
        if let RunEvent::ExitRequested { .. } | RunEvent::Exit = event {
            manager_for_events.shutdown();
        }
    });
}
