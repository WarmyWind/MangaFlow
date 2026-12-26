<#
.SYNOPSIS
    Single-Command Commercial Release Auditor for MangaFlowStudio v2.0.0 ("2100 Edition").
.DESCRIPTION
    Performs an exhaustive commercial pre-flight verification across `dist_release\` and the
    compiled Tauri 2 native shell:
      (A) PE Binary Audit (`MangaFlowStudio.exe`):
          - Verifies ZERO external MinGW runtime DLL dependencies (`libgcc*`, `libwinpthread*`, `libstdc++*`).
          - Verifies ALL 4 required Windows PE resource types (`ICON`, `GROUP_ICON`, `VERSIONINFO`, `MANIFEST`)
            are embedded cleanly.
      (B) Release Package & SHA-256 Integrity Audit (`dist_release\`):
          - Verifies NSIS installer (`MangaFlowStudio_<ver>_x64-setup.exe`), WiX MSI installer
            (`MangaFlowStudio_<ver>_x64_zh-CN.msi`), Portable Win64 folder (`MangaFlowStudio.exe`,
            `mangaflow-daemon.exe`, `WebView2Loader.dll`, `PORTABLE_MODE`, `README.txt`), and
            `SHA256SUMS.txt` all exist with non-trivial sizes.
          - Recomputes and validates EVERY SHA-256 hash listed in `SHA256SUMS.txt`.
      (C) Isolated Zero-Python-PATH Sidecar Smoke Test (`desktop/smoke_test_sidecar.py`):
          - Copies `mangaflow-daemon.exe` into an isolated temp folder with `PATH=C:\Windows\System32;C:\Windows`
            and validates `92+` Command Bus tools, all 6 bundled `.mp3` BGM HTTP 206 streams,
            `/telemetry`, `/palette`, `/waveform`, enriched `/projects` metadata, `ffmpeg_available=true`,
            all 3 bundled CJK fonts, 9 Doctor checks, and graceful `exit_code=0` with 0 orphan processes!
.EXAMPLE
    .\scripts\verify_v2_release.ps1
    .\scripts\verify_v2_release.ps1 -BinaryAuditOnly
    .\scripts\verify_v2_release.ps1 -MinTools 93
#>

[CmdletBinding()]
param(
    [string]$ReleaseDir = "",
    [int]$MinTools = 99,
    [switch]$BinaryAuditOnly,
    [switch]$SkipSidecarSmoke
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$ScriptDir  = Split-Path -Parent $MyInvocation.MyCommand.Path
$StudioRoot = (Resolve-Path (Join-Path $ScriptDir "..")).Path
$TauriDir   = Join-Path $StudioRoot "src-tauri"
$VenvPython = Join-Path $StudioRoot ".venv\Scripts\python.exe"
$SmokePy    = Join-Path $StudioRoot "desktop\smoke_test_sidecar.py"
if (-not $ReleaseDir) {
    $ReleaseDir = Join-Path $StudioRoot "dist_release"
}

$AppVersion = (Get-Content (Join-Path $TauriDir "tauri.conf.json") -Raw -Encoding UTF8 | ConvertFrom-Json).version
$Failures   = New-Object System.Collections.Generic.List[string]

function Write-Banner {
    param([string]$Text)
    Write-Host ""
    Write-Host "==================================================================" -ForegroundColor Cyan
    Write-Host "  $Text" -ForegroundColor Cyan
    Write-Host "==================================================================" -ForegroundColor Cyan
}

function Pass-Check {
    param([string]$Msg)
    Write-Host "  [PASS] $Msg" -ForegroundColor Green
}

function Fail-Check {
    param([string]$Msg)
    Write-Host "  [FAIL] $Msg" -ForegroundColor Red
    $script:Failures.Add($Msg) | Out-Null
}

function Find-LlvmReadobj {
    $toolchains = Get-ChildItem "$env:USERPROFILE\.rustup\toolchains" -Directory -ErrorAction SilentlyContinue
    foreach ($tc in $toolchains) {
        $cand = Get-ChildItem (Join-Path $tc.FullName "lib\rustlib") -Recurse -Filter "llvm-readobj.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($cand) {
            return @{
                Exe   = $cand.FullName
                TcBin = Join-Path $tc.FullName "bin"
                RlBin = $cand.DirectoryName
            }
        }
    }
    return $null
}

Write-Host "MangaFlowStudio Commercial Release Auditor (Expected Version: v$AppVersion)" -ForegroundColor Green
Write-Host "  Studio Root : $StudioRoot"
Write-Host "  Release Dir : $ReleaseDir"

# ----------------------------------------------------------------------------
# (A) PE Binary Audit: Zero MinGW Runtime DLLs + Embedded Windows Resources
# ----------------------------------------------------------------------------
Write-Banner "[A/3] PE Binary Audit (Imports & Embedded Windows Resources)"

$PortableExe = Join-Path $ReleaseDir "MangaFlowStudio-Portable-win64\MangaFlowStudio.exe"
$TargetExe   = Join-Path $TauriDir "target\release\mangaflow-studio-desktop.exe"
$ExeToAudit  = if ((-not $BinaryAuditOnly) -and (Test-Path $PortableExe)) { $PortableExe } else { $TargetExe }

if (-not (Test-Path $ExeToAudit)) {
    Fail-Check "Compiled release executable not found at $ExeToAudit"
} else {
    $sizeMb = [Math]::Round((Get-Item $ExeToAudit).Length / 1MB, 2)
    Pass-Check "Located release shell: $ExeToAudit ($sizeMb MB)"

    $ro = Find-LlvmReadobj
    if ($null -eq $ro) {
        Fail-Check "llvm-readobj.exe not found in rustup toolchains; cannot audit PE headers"
    } else {
        $origPath = $env:PATH
        $env:PATH = "$($ro.TcBin);$($ro.RlBin);$origPath"
        try {
            $importLines = (& $ro.Exe --coff-imports $ExeToAudit | Select-String -Pattern '^\s+Name:') |
                ForEach-Object { ($_.Line -replace '^\s+Name:\s*', '').Trim() }
            $uniqueDlls = $importLines | Select-Object -Unique
            $forbidden = $uniqueDlls | Where-Object { $_ -match '^(libgcc|libwinpthread|libstdc\+\+|mingwm|msys-)' }
            if (@($forbidden).Count -gt 0) {
                Fail-Check "Forbidden MinGW/MSYS runtime DLL dependencies detected: $($forbidden -join ', ')"
            } else {
                Pass-Check "ZERO MinGW runtime DLL dependencies ($($uniqueDlls.Count) clean OS/WebView2 DLL imports)"
            }

            if ($uniqueDlls -contains "dwmapi.dll") {
                Pass-Check "Windows 11 DWM optics linked cleanly (dwmapi.dll imported)"
            } else {
                Fail-Check "Expected dwmapi.dll import missing (DWM titlebar optics not linked)"
            }

            $resLines = (& $ro.Exe --coff-resources $ExeToAudit | Select-String -Pattern 'Total Number of Resources|Type:') |
                ForEach-Object { $_.Line.Trim() }
            $resJoined = $resLines -join "`n"
            foreach ($reqType in @("Type: ICON", "Type: GROUP_ICON", "Type: VERSIONINFO", "Type: MANIFEST")) {
                if ($resJoined -match [Regex]::Escape($reqType)) {
                    Pass-Check "Embedded PE resource verified: $reqType"
                } else {
                    Fail-Check "Missing embedded PE resource: $reqType"
                }
            }
        }
        finally {
            $env:PATH = $origPath
        }
    }
}

if (-not $BinaryAuditOnly) {
    # ------------------------------------------------------------------------
    # (B) Release Deliverables & SHA-256 Checksum Integrity Audit
    # ------------------------------------------------------------------------
    Write-Banner "[B/3] Release Package & SHA-256 Integrity Audit (v$AppVersion)"

    $ExpectedFiles = @(
        @{ Rel = "MangaFlowStudio_${AppVersion}_x64-setup.exe";                 MinMB = 50.0; Label = "NSIS Commercial Installer (.exe)" },
        @{ Rel = "MangaFlowStudio_${AppVersion}_x64_zh-CN.msi";                 MinMB = 50.0; Label = "WiX Enterprise Installer (.msi)" },
        @{ Rel = "MangaFlowStudio-Portable-win64\MangaFlowStudio.exe";          MinMB = 2.0;  Label = "Portable Native Shell (.exe)" },
        @{ Rel = "MangaFlowStudio-Portable-win64\mangaflow-daemon.exe";         MinMB = 50.0; Label = "Portable Frozen Core Sidecar (.exe)" },
        @{ Rel = "MangaFlowStudio-Portable-win64\WebView2Loader.dll";           MinMB = 0.05; Label = "Portable WebView2Loader.dll" },
        @{ Rel = "MangaFlowStudio-Portable-win64\PORTABLE_MODE";                MinMB = 0.0;  Label = "Portable Mode Marker" },
        @{ Rel = "MangaFlowStudio-Portable-win64\README.txt";                   MinMB = 0.0;  Label = "Portable README.txt" },
        @{ Rel = "SHA256SUMS.txt";                                              MinMB = 0.0;  Label = "SHA256SUMS.txt Manifest" }
    )

    foreach ($item in $ExpectedFiles) {
        $fp = Join-Path $ReleaseDir $item.Rel
        if (-not (Test-Path $fp)) {
            Fail-Check "Missing release artifact: $($item.Rel) ($($item.Label))"
        } else {
            $mb = [Math]::Round((Get-Item $fp).Length / 1MB, 2)
            if ($mb -lt $item.MinMB) {
                Fail-Check "Artifact unexpectedly small: $($item.Rel) ($mb MB < $($item.MinMB) MB)"
            } else {
                Pass-Check "$($item.Label): $($item.Rel) ($mb MB)"
            }
        }
    }

    # Verify zero stale older-version installers inside dist_release\
    $stale = Get-ChildItem -Path $ReleaseDir -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Extension -in @(".exe", ".msi") -and $_.Name -notlike "*_${AppVersion}_*" }
    if (@($stale).Count -gt 0) {
        Fail-Check "Stale older-version installer(s) found in dist_release\: $(($stale | ForEach-Object { $_.Name }) -join ', ')"
    } else {
        Pass-Check "Zero stale older-version installers in dist_release\"
    }

    # Validate every hash listed in SHA256SUMS.txt
    $SumFile = Join-Path $ReleaseDir "SHA256SUMS.txt"
    if (Test-Path $SumFile) {
        $lines = Get-Content $SumFile | Where-Object { $_.Trim() -ne "" }
        if (@($lines).Count -lt 5) {
            Fail-Check "SHA256SUMS.txt has fewer than 5 entries (got $(@($lines).Count))"
        } else {
            $verifiedCount = 0
            foreach ($line in $lines) {
                if ($line -match '^([0-9a-fA-F]{64})\s+(.+)$') {
                    $expectedHash = $Matches[1].ToLowerInvariant()
                    $relPath      = $Matches[2].Trim()
                    $targetPath   = Join-Path $ReleaseDir $relPath
                    if (-not (Test-Path $targetPath)) {
                        Fail-Check "SHA256SUMS references missing file: $relPath"
                    } else {
                        $actualHash = (Get-FileHash -Path $targetPath -Algorithm SHA256).Hash.ToLowerInvariant()
                        if ($actualHash -ne $expectedHash) {
                            Fail-Check "SHA256 mismatch for $relPath (expected $expectedHash, actual $actualHash)"
                        } else {
                            $verifiedCount++
                        }
                    }
                } else {
                    Fail-Check "Malformed line in SHA256SUMS.txt: $line"
                }
            }
            if ($verifiedCount -eq @($lines).Count) {
                Pass-Check "All $verifiedCount/$verifiedCount SHA-256 checksums verified cleanly!"
            }
        }
    }

    # ------------------------------------------------------------------------
    # (C) Isolated Zero-Python-PATH Sidecar Smoke Verification (92+ Tools, 6 BGM 206, Telemetry)
    # ------------------------------------------------------------------------
    if (-not $SkipSidecarSmoke) {
        Write-Banner "[C/3] Isolated Zero-Python-PATH Sidecar Smoke Verification (min_tools=$MinTools)"
        $SidecarBin = Join-Path $ReleaseDir "MangaFlowStudio-Portable-win64\mangaflow-daemon.exe"
        if (-not (Test-Path $SidecarBin)) {
            Fail-Check "Cannot run sidecar smoke test; missing $SidecarBin"
        } elseif (-not (Test-Path $VenvPython)) {
            Fail-Check "Test harness Python not found at $VenvPython"
        } else {
            $prevPref = $ErrorActionPreference
            $ErrorActionPreference = "Continue"
            $smokeOut = & $VenvPython $SmokePy --bin $SidecarBin --min-tools $MinTools 2>&1
            $smokeExit = $LASTEXITCODE
            $ErrorActionPreference = $prevPref
            if ($smokeExit -ne 0) {
                Fail-Check "Zero-Python sidecar smoke test failed (exit=$smokeExit):`n$($smokeOut -join "`n")"
            } else {
                $smokeText = ($smokeOut -join "`n")
                Write-Host $smokeText
                try {
                    $parsed = $smokeText | ConvertFrom-Json
                    if ($parsed.ok -and $parsed.zero_python_path -and $parsed.tools_count -ge $MinTools -and $parsed.m7_bgm_206_verified -eq 6 -and $parsed.m8_sfx_206_verified -eq 8 -and $parsed.m8_panel_layers_ok -and $parsed.m8_banned_copy_hits -eq 0 -and $parsed.m9_page_templates_count -ge 28 -and $parsed.m9_safety_guards_ok -and $parsed.m10_style_lock_ok -and $parsed.m10_style_lock_tools_ok -and $parsed.m7_projects_enriched_ok -and $parsed.m7_telemetry_http -eq 200 -and $parsed.m7_share_poster_ok -and $parsed.m7_share_poster_size -eq "1200x1600" -and $parsed.m5_ffmpeg_available) {
                        Pass-Check "Zero-Python Sidecar Smoke PASSED (tools=$($parsed.tools_count), M10 Style Lock v2 OK [score=$($parsed.m10_coherence_score)], M9 templates=$($parsed.m9_page_templates_count), 6/6 BGM + 8/8 SFX HTTP 206, 2.5D Layers OK [$($parsed.m8_panel_layers_method)], 0 banned copy hits, Share Poster 1200x1600, ffmpeg=True, startup=$($parsed.startup_sec)s, shutdown=$($parsed.shutdown_sec)s)"
                    } else {
                        Fail-Check "Sidecar smoke JSON did not satisfy all v2.0.0 assertions"
                    }
                }
                catch {
                    Fail-Check "Failed parsing smoke_test_sidecar.py JSON output: $_"
                }
            }

            $orphans = Get-Process -Name "mangaflow-daemon*" -ErrorAction SilentlyContinue
            if (@($orphans).Count -gt 0) {
                Fail-Check "Detected $(@($orphans).Count) orphan mangaflow-daemon process(es) after shutdown!"
            } else {
                Pass-Check "Zero orphan mangaflow-daemon processes remaining"
            }
        }
    } else {
        Write-Host "  [SKIP] Sidecar smoke test skipped (-SkipSidecarSmoke)" -ForegroundColor Yellow
    }
}

Write-Host ""
Write-Host "==================================================================" -ForegroundColor Cyan
if ($Failures.Count -eq 0) {
    Write-Host "  RELEASE AUDIT PASSED — 0 FAILURES (MangaFlowStudio v$AppVersion)" -ForegroundColor Green
    Write-Host "==================================================================" -ForegroundColor Cyan
    exit 0
} else {
    Write-Host "  RELEASE AUDIT FAILED — $($Failures.Count) FAILURE(S):" -ForegroundColor Red
    foreach ($f in $Failures) {
        Write-Host "    - $f" -ForegroundColor Red
    }
    Write-Host "==================================================================" -ForegroundColor Cyan
    exit 1
}
