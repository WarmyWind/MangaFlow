//! Lightweight Windows resource compiler shim (`windres.exe`) for GNU/LLD Tauri 2 builds
//! on machines with Windows SDK (`rc.exe`) + built-in `.NET cvtres.exe` + Rust `llvm-ar.exe`.
//!
//! Accepts GNU `windres` arguments invoked by `embed-resource`:
//!   windres --input <rc> --output <out> [--include-dir <dir>] [--target ...] [-c 65001] [-D ...] [-I ...]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{exit, Command};

fn find_rc_exe() -> PathBuf {
    if let Ok(p) = env::var("WINDRES_RC_EXE") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return pb;
        }
    }
    let kits_bin = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
    if let Ok(entries) = fs::read_dir(kits_bin) {
        let mut versions: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path().join("x64").join("rc.exe"))
            .filter(|p| p.is_file())
            .collect();
        versions.sort();
        if let Some(latest) = versions.pop() {
            return latest;
        }
    }
    PathBuf::from("rc.exe")
}

fn find_cvtres_exe() -> PathBuf {
    if let Ok(p) = env::var("WINDRES_CVTRES_EXE") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return pb;
        }
    }
    let dotnet = PathBuf::from(r"C:\Windows\Microsoft.NET\Framework64\v4.0.30319\cvtres.exe");
    if dotnet.is_file() {
        return dotnet;
    }
    PathBuf::from("cvtres.exe")
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        // `embed-resource::is_runnable("windres")` spawns `windres` with no args to check presence.
        exit(0);
    }

    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut include_dirs: Vec<String> = Vec::new();
    let mut defines: Vec<String> = Vec::new();
    let mut codepage: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        match a.as_str() {
            "-V" | "--version" => {
                println!("GNU windres (MangaFlowStudio rc+cvtres shim) 2.44");
                exit(0);
            }
            "--input" | "-i" => {
                i += 1;
                if i < args.len() {
                    input = Some(args[i].clone());
                }
            }
            "--output" | "-o" => {
                i += 1;
                if i < args.len() {
                    output = Some(args[i].clone());
                }
            }
            "--include-dir" | "-I" => {
                i += 1;
                if i < args.len() {
                    include_dirs.push(args[i].clone());
                }
            }
            "-D" | "--define" => {
                i += 1;
                if i < args.len() {
                    defines.push(args[i].clone());
                }
            }
            "-c" | "--codepage" => {
                i += 1;
                if i < args.len() {
                    codepage = Some(args[i].clone());
                }
            }
            "--target" | "-F" | "-O" | "--output-format" => {
                i += 1;
            }
            other => {
                if let Some(v) = other.strip_prefix("--input=") {
                    input = Some(v.to_string());
                } else if let Some(v) = other.strip_prefix("--output=") {
                    output = Some(v.to_string());
                } else if let Some(v) = other.strip_prefix("--include-dir=") {
                    include_dirs.push(v.to_string());
                } else if let Some(v) = other.strip_prefix("-I") {
                    if !v.is_empty() {
                        include_dirs.push(v.to_string());
                    }
                } else if let Some(v) = other.strip_prefix("-D") {
                    if !v.is_empty() {
                        defines.push(v.to_string());
                    }
                }
            }
        }
        i += 1;
    }

    let Some(rc_in) = input else {
        eprintln!("windres shim: missing --input");
        exit(1);
    };
    let Some(out_path_str) = output else {
        eprintln!("windres shim: missing --output");
        exit(1);
    };

    let out_path = PathBuf::from(&out_path_str);
    let out_parent = out_path.parent().unwrap_or_else(|| Path::new("."));
    let stem = out_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("resource");
    let res_path = out_parent.join(format!("{}.res", stem));
    let obj_path = out_parent.join(format!("{}.obj", stem));

    // Step 1: Compile .rc -> .res with Windows SDK rc.exe
    let rc_exe = find_rc_exe();
    let mut rc_cmd = Command::new(&rc_exe);
    rc_cmd.arg("/nologo");
    if let Some(cp) = codepage {
        rc_cmd.arg(format!("/c{}", cp));
    } else {
        rc_cmd.arg("/c65001");
    }
    for inc in &include_dirs {
        rc_cmd.arg("/I").arg(inc);
    }
    for def in &defines {
        rc_cmd.arg("/D").arg(def);
    }
    rc_cmd.arg("/fo").arg(&res_path).arg(&rc_in);

    let rc_status = rc_cmd.status().unwrap_or_else(|e| {
        eprintln!("windres shim: failed running {}: {}", rc_exe.display(), e);
        exit(1);
    });
    if !rc_status.success() {
        eprintln!("windres shim: rc.exe exited with {}", rc_status);
        exit(rc_status.code().unwrap_or(1));
    }

    // Step 2: Convert .res -> 64-bit COFF .obj with cvtres.exe
    let cvtres_exe = find_cvtres_exe();
    let cvt_status = Command::new(&cvtres_exe)
        .arg("/NOLOGO")
        .arg("/MACHINE:X64")
        .arg(format!("/OUT:{}", obj_path.display()))
        .arg(&res_path)
        .status()
        .unwrap_or_else(|e| {
            eprintln!("windres shim: failed running {}: {}", cvtres_exe.display(), e);
            exit(1);
        });
    if !cvt_status.success() {
        eprintln!("windres shim: cvtres.exe exited with {}", cvt_status);
        exit(cvt_status.code().unwrap_or(1));
    }

    // Step 3: Write raw COFF .obj directly to `out_path` (matching GNU `windres --output-format=coff`,
    // even when `embed-resource` names the output `lib<prefix>.a`, so `ld.lld` always links `.rsrc`!).
    fs::copy(&obj_path, &out_path).unwrap_or_else(|e| {
        eprintln!("windres shim: failed copying COFF obj: {}", e);
        exit(1);
    });

    let _ = fs::remove_file(&res_path);
    let _ = fs::remove_file(&obj_path);
}
