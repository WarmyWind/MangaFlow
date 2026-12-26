<#
.SYNOPSIS
    Repeatable Commercial Windows Desktop Release Builder for MangaFlowStudio.
.DESCRIPTION
    Builds a true standalone Windows desktop distribution (ZERO Python/Node/venv required):
      Step 1: Generate / verify commercial app icons & NSIS artwork (`src-tauri/icons/`)
      Step 2: Build React + TypeScript + Vite frontend (`frontend/dist/`)
      Step 3: Freeze Python Core Daemon Sidecar with PyInstaller ->
              `src-tauri/binaries/mangaflow-daemon-x86_64-pc-windows-msvc.exe`
              (+ GNU triple alias `mangaflow-daemon-x86_64-pc-windows-gnu.exe` when using GNU/LLD)
      Step 4: Build Tauri 2 native Windows installers (NSIS `.exe` + MSI `.msi`) via `@tauri-apps/cli@2`
              Auto-detects MSVC `link.exe` OR falls back seamlessly to self-contained Rust GNU + `rust-lld`
              + `llvm-dlltool` + Windows SDK `rc.exe`/`cvtres.exe` shim (zero Visual Studio required!).
      Step 5: Assemble Portable Standalone Folder + copy all release artifacts + SHA256SUMS.txt
              into `dist_release\`
.EXAMPLE
    .\scripts\build_desktop_installer.ps1
    .\scripts\build_desktop_installer.ps1 -SkipFrontend
    .\scripts\build_desktop_installer.ps1 -SidecarOnly
    .\scripts\build_desktop_installer.ps1 -Targets nsis
#>

[CmdletBinding()]
param(
    [switch]$SkipFrontend,
    [switch]$SkipIcons,
    [switch]$SkipSidecar,
    [switch]$SidecarOnly,
    [string]$Targets = "nsis,msi"
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$ScriptDir   = Split-Path -Parent $MyInvocation.MyCommand.Path
$StudioRoot  = (Resolve-Path (Join-Path $ScriptDir "..")).Path
$FrontendDir = Join-Path $StudioRoot "frontend"
$TauriDir    = Join-Path $StudioRoot "src-tauri"
$DesktopDir  = Join-Path $StudioRoot "desktop"
$BinariesDir = Join-Path $TauriDir "binaries"
$VenvPython  = Join-Path $StudioRoot ".venv\Scripts\python.exe"
$ReleaseDir  = Join-Path $StudioRoot "dist_release"
$SidecarMsvc = Join-Path $BinariesDir "mangaflow-daemon-x86_64-pc-windows-msvc.exe"
$SidecarGnu  = Join-Path $BinariesDir "mangaflow-daemon-x86_64-pc-windows-gnu.exe"

$TotalTimer = [System.Diagnostics.Stopwatch]::StartNew()

function Write-Step {
    param([string]$Message)
    Write-Host ""
    Write-Host "==================================================================" -ForegroundColor Cyan
    Write-Host "  $Message" -ForegroundColor Cyan
    Write-Host "==================================================================" -ForegroundColor Cyan
}

function Assert-LastExit {
    param([string]$Label)
    if ($LASTEXITCODE -ne 0) {
        throw "$Label failed with exit code $LASTEXITCODE"
    }
}

function Sync-SidecarTripleAlias {
    param([string]$SrcMsvc, [string]$DstGnu)
    if (Test-Path $DstGnu) {
        Remove-Item -Force $DstGnu
    }
    try {
        New-Item -ItemType HardLink -Path $DstGnu -Target $SrcMsvc | Out-Null
    }
    catch {
        Copy-Item $SrcMsvc $DstGnu -Force
    }
}

function Configure-RustToolchain {
    # Prefer MSVC if `link.exe` is already in PATH; otherwise configure self-contained Rust GNU + rust-lld!
    $hasMsvcLink = $null -ne (Get-Command "link.exe" -ErrorAction SilentlyContinue)
    if ($hasMsvcLink) {
        Write-Host "  Rust toolchain : native MSVC (link.exe detected)" -ForegroundColor Green
        return @{ Mode = "msvc"; Toolchain = $null; TargetTriple = "x86_64-pc-windows-msvc" }
    }

    $toolchains = (& rustup toolchain list) -split "`r?`n" | ForEach-Object { ($_ -split "\s+")[0].Trim() } | Where-Object { $_ -like "*-x86_64-pc-windows-gnu" }
    $gnuTc = $toolchains | Select-Object -First 1
    if (-not $gnuTc) {
        throw "Neither MSVC link.exe nor a rustup *-x86_64-pc-windows-gnu toolchain was found."
    }

    $tcRoot = Join-Path $env:USERPROFILE ".rustup\toolchains\$gnuTc"
    $tcBin  = Join-Path $tcRoot "bin"
    $rlBin  = Join-Path $tcRoot "lib\rustlib\x86_64-pc-windows-gnu\bin"
    $llvmAr = Join-Path $rlBin "llvm-ar.exe"

    if (-not (Test-Path $llvmAr)) {
        Write-Host "  Installing rustup llvm-tools component for $gnuTc..." -ForegroundColor Yellow
        $env:NO_PROXY = "*"
        $env:no_proxy = "*"
        & rustup component add llvm-tools --toolchain $gnuTc
        Assert-LastExit "rustup component add llvm-tools"
    }

    $toolsDir = Join-Path $TauriDir "target\tools"
    New-Item -ItemType Directory -Force -Path $toolsDir | Out-Null

    # Multi-call llvm-ar.exe -> dlltool.exe / llvm-dlltool.exe (generates COFF import libs for raw-dylib)
    Copy-Item $llvmAr (Join-Path $toolsDir "dlltool.exe") -Force
    Copy-Item $llvmAr (Join-Path $toolsDir "llvm-dlltool.exe") -Force

    # Locate Windows SDK rc.exe
    $winKitBin = ""
    $kitsRoot = "C:\Program Files (x86)\Windows Kits\10\bin"
    if (Test-Path $kitsRoot) {
        $latestRcDir = Get-ChildItem $kitsRoot -Directory -ErrorAction SilentlyContinue |
            Sort-Object Name |
            ForEach-Object { Join-Path $_.FullName "x64" } |
            Where-Object { Test-Path (Join-Path $_ "rc.exe") } |
            Select-Object -Last 1
        if ($latestRcDir) { $winKitBin = $latestRcDir }
    }

    $pathParts = @($toolsDir, $tcBin, $rlBin)
    if ($winKitBin) { $pathParts += $winKitBin }
    $env:PATH = ($pathParts -join ";") + ";" + $env:PATH
    $env:RUSTUP_TOOLCHAIN = $gnuTc

    # Compile lightweight windres.exe shim (wraps Windows SDK rc.exe + .NET cvtres.exe + llvm-ar)
    $windresExe = Join-Path $toolsDir "windres.exe"
    $windresSrc = Join-Path $DesktopDir "windres_shim.rs"
    if (-not (Test-Path $windresExe) -or ((Get-Item $windresSrc).LastWriteTimeUtc -gt (Get-Item $windresExe).LastWriteTimeUtc)) {
        Write-Host "  Compiling windres.exe resource shim..." -ForegroundColor Yellow
        & rustup run $gnuTc rustc $windresSrc -O -o $windresExe -C linker=rust-lld -C linker-flavor=ld.lld
        Assert-LastExit "Compile windres shim"
    }

    Write-Host "  Rust toolchain : $gnuTc (self-contained rust-lld + llvm-dlltool + rc/cvtres)" -ForegroundColor Green
    return @{ Mode = "gnu-lld"; Toolchain = $gnuTc; TargetTriple = "x86_64-pc-windows-gnu" }
}

if (-not (Test-Path $VenvPython)) {
    throw "Python venv not found at $VenvPython"
}

Write-Host "MangaFlowStudio Desktop Release Builder" -ForegroundColor Green
Write-Host "  Studio Root : $StudioRoot"
Write-Host "  Python      : $VenvPython"
Write-Host "  Output Dir  : $ReleaseDir"

# ----------------------------------------------------------------------------
# Step 1: Commercial Icons & NSIS Installer Artwork
# ----------------------------------------------------------------------------
if (-not $SkipIcons) {
    Write-Step "[1/5] Generating Commercial App Icons & NSIS Artwork"
    $t = [System.Diagnostics.Stopwatch]::StartNew()
    & $VenvPython (Join-Path $DesktopDir "generate_icons.py")
    Assert-LastExit "Icon generation"
    Write-Host ("  Completed in {0:N1}s" -f $t.Elapsed.TotalSeconds) -ForegroundColor Green
}

# ----------------------------------------------------------------------------
# Step 2: Frontend Production Bundle (Vite + TypeScript)
# ----------------------------------------------------------------------------
if (-not $SkipFrontend) {
    Write-Step "[2/5] Building Frontend Production SPA (frontend/dist)"
    $t = [System.Diagnostics.Stopwatch]::StartNew()
    Push-Location $FrontendDir
    try {
        if (-not (Test-Path (Join-Path $FrontendDir "node_modules"))) {
            npm ci
            Assert-LastExit "npm ci"
        }
        npm run build
        Assert-LastExit "frontend npm run build"
    }
    finally {
        Pop-Location
    }
    if (-not (Test-Path (Join-Path $FrontendDir "dist\index.html"))) {
        throw "Frontend build did not produce frontend/dist/index.html"
    }
    Write-Host ("  Completed in {0:N1}s" -f $t.Elapsed.TotalSeconds) -ForegroundColor Green
} else {
    Write-Host "[2/5] Skipping frontend build (-SkipFrontend)" -ForegroundColor Yellow
}

# ----------------------------------------------------------------------------
# Step 3: PyInstaller Frozen Core Daemon Sidecar
# ----------------------------------------------------------------------------
if (-not $SkipSidecar) {
    Write-Step "[3/5] Building PyInstaller Standalone Core Daemon Sidecar"
    $t = [System.Diagnostics.Stopwatch]::StartNew()
    New-Item -ItemType Directory -Force -Path $BinariesDir | Out-Null
    $PyWorkDir = Join-Path $StudioRoot ".build_pyinstaller"

    & $VenvPython -m PyInstaller `
        --clean `
        --noconfirm `
        --distpath $BinariesDir `
        --workpath $PyWorkDir `
        (Join-Path $DesktopDir "mangaflow_daemon.spec")
    Assert-LastExit "PyInstaller sidecar build"

    if (-not (Test-Path $SidecarMsvc)) {
        throw "Expected PyInstaller sidecar not found at $SidecarMsvc"
    }
    Sync-SidecarTripleAlias -SrcMsvc $SidecarMsvc -DstGnu $SidecarGnu

    $sizeMb = [Math]::Round((Get-Item $SidecarMsvc).Length / 1MB, 2)
    Write-Host ("  Built mangaflow-daemon sidecar ({0} MB) in {1:N1}s" -f $sizeMb, $t.Elapsed.TotalSeconds) -ForegroundColor Green
} else {
    Write-Host "[3/5] Skipping sidecar build (-SkipSidecar)" -ForegroundColor Yellow
    if (-not (Test-Path $SidecarMsvc)) {
        throw "Sidecar binary missing at $SidecarMsvc"
    }
    Sync-SidecarTripleAlias -SrcMsvc $SidecarMsvc -DstGnu $SidecarGnu
}

if ($SidecarOnly) {
    Write-Host ""
    Write-Host ("Sidecar-only build complete in {0:N1}s -> {1}" -f $TotalTimer.Elapsed.TotalSeconds, $SidecarMsvc) -ForegroundColor Green
    exit 0
}

# ----------------------------------------------------------------------------
# Step 4: Tauri 2 Native Desktop Build (NSIS .exe + MSI .msi)
# ----------------------------------------------------------------------------
Write-Step "[4/5] Building Tauri 2 Native Windows Installers (targets: $Targets)"
$t = [System.Diagnostics.Stopwatch]::StartNew()
$TargetList = $Targets.Split(",") | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" }

# Bypass stale user-level git http.proxy entries when direct crates.io/GitHub access works
if (-not $env:NO_PROXY) { $env:NO_PROXY = "*" }
if (-not $env:no_proxy) { $env:no_proxy = "*" }
$env:TAURI_CLI_NO_DEV_SERVER_WAIT = "true"

$tcInfo = Configure-RustToolchain

Push-Location $TauriDir
try {
    & npx --yes @tauri-apps/cli@2 build --bundles ($TargetList -join ",")
    if ($LASTEXITCODE -ne 0) {
        if ($TargetList -contains "nsis" -and $TargetList -contains "msi") {
            Write-Warning "Combined nsis,msi bundle failed (code $LASTEXITCODE); retrying NSIS-only build..."
            & npx --yes @tauri-apps/cli@2 build --bundles nsis
            Assert-LastExit "Tauri NSIS build"
        } else {
            throw "Tauri build failed with exit code $LASTEXITCODE"
        }
    }
}
finally {
    Pop-Location
}
Write-Host ("  Tauri build completed in {0:N1}s" -f $t.Elapsed.TotalSeconds) -ForegroundColor Green

# ----------------------------------------------------------------------------
# Step 5: Assemble dist_release\ (Installers + Portable Folder + Checksums)
# ----------------------------------------------------------------------------
Write-Step "[5/5] Assembling Release Artifacts & Portable Folder in dist_release\"
$t = [System.Diagnostics.Stopwatch]::StartNew()

if (Test-Path $ReleaseDir) {
    Remove-Item -Recurse -Force $ReleaseDir
}
New-Item -ItemType Directory -Force -Path $ReleaseDir | Out-Null

$TargetReleaseDir = Join-Path $TauriDir "target\release"
$BundleDir        = Join-Path $TargetReleaseDir "bundle"
$AppVersion       = (Get-Content (Join-Path $TauriDir "tauri.conf.json") -Raw -Encoding UTF8 | ConvertFrom-Json).version

# Copy NSIS .exe installers for the current release version only
$NsisDir = Join-Path $BundleDir "nsis"
if (Test-Path $NsisDir) {
    Get-ChildItem -Path $NsisDir -Filter "*_${AppVersion}_*.exe" | ForEach-Object {
        Copy-Item $_.FullName -Destination (Join-Path $ReleaseDir $_.Name) -Force
    }
}

# Copy MSI .msi installers for the current release version only
$MsiDir = Join-Path $BundleDir "msi"
if (Test-Path $MsiDir) {
    Get-ChildItem -Path $MsiDir -Filter "*_${AppVersion}_*.msi" | ForEach-Object {
        Copy-Item $_.FullName -Destination (Join-Path $ReleaseDir $_.Name) -Force
    }
}

# Assemble true Portable Standalone Folder (zero install, zero Python/Node/venv!)
$PortableDir = Join-Path $ReleaseDir "MangaFlowStudio-Portable-win64"
New-Item -ItemType Directory -Force -Path $PortableDir | Out-Null

$MainExe = Join-Path $TargetReleaseDir "mangaflow-studio-desktop.exe"
if (-not (Test-Path $MainExe)) {
    throw "Compiled Tauri binary not found at $MainExe"
}
Copy-Item $MainExe -Destination (Join-Path $PortableDir "MangaFlowStudio.exe") -Force
Copy-Item $SidecarMsvc -Destination (Join-Path $PortableDir "mangaflow-daemon.exe") -Force
$WebView2Dll = Join-Path $TargetReleaseDir "WebView2Loader.dll"
if (Test-Path $WebView2Dll) {
    Copy-Item $WebView2Dll -Destination (Join-Path $PortableDir "WebView2Loader.dll") -Force
}
Set-Content -Path (Join-Path $PortableDir "PORTABLE_MODE") -Value "Projects are stored in .\projects next to MangaFlowStudio.exe" -Encoding UTF8

$PortableReadme = @"
MangaFlowStudio Standalone Portable Edition (Windows x64)
=========================================================
1. Double-click MangaFlowStudio.exe to launch. No Python, Node.js, or venv required!
2. Because PORTABLE_MODE exists in this folder, created projects are stored locally in .\projects\.
   Delete PORTABLE_MODE if you prefer storing projects in %USERPROFILE%\Documents\MangaFlowStudio\Projects.
3. Optional AI Engines:
   - Local ComfyUI (default http://127.0.0.1:8088) — auto-releases GPU VRAM on exit.
   - Cloud / External APIs & gflow — configurable directly inside Studio settings.
"@
Set-Content -Path (Join-Path $PortableDir "README.txt") -Value $PortableReadme -Encoding UTF8

# Write SHA256SUMS.txt for all top-level installer binaries + portable executables
$HashLines = @()
Get-ChildItem -Path $ReleaseDir -File | Where-Object { $_.Extension -in @(".exe", ".msi") } | ForEach-Object {
    $h = (Get-FileHash -Path $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    $HashLines += "$h  $($_.Name)"
}
foreach ($rel in @("MangaFlowStudio-Portable-win64\MangaFlowStudio.exe", "MangaFlowStudio-Portable-win64\mangaflow-daemon.exe", "MangaFlowStudio-Portable-win64\WebView2Loader.dll")) {
    $fp = Join-Path $ReleaseDir $rel
    if (Test-Path $fp) {
        $h = (Get-FileHash -Path $fp -Algorithm SHA256).Hash.ToLowerInvariant()
        $HashLines += "$h  $rel"
    }
}
Set-Content -Path (Join-Path $ReleaseDir "SHA256SUMS.txt") -Value ($HashLines -join "`r`n") -Encoding UTF8

Write-Host ""
Write-Host "==================================================================" -ForegroundColor Green
Write-Host ("  ALL DONE in {0:N1}s!" -f $TotalTimer.Elapsed.TotalSeconds) -ForegroundColor Green
Write-Host "==================================================================" -ForegroundColor Green
Get-ChildItem -Path $ReleaseDir | Select-Object Name, @{Name="SizeMB";Expression={if ($_.PSIsContainer) { "<DIR>" } else { [Math]::Round($_.Length / 1MB, 2) }}} | Format-Table -AutoSize
