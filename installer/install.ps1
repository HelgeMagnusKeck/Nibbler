# install.ps1 - installs Nibbler for this Windows user: checks the PC, copies the program, fetches the model files
# (from Hugging Face, or from a folder with -Source) and checks every file's sha256, then adds Start Menu shortcuts.
# Rerun it to repair or update: files that are already right are kept. "Install Nibbler.cmd" runs it with a
# double-click. Plain ASCII source; runs in Windows PowerShell 5.1 and pwsh 7.
#   install.ps1                          to %LOCALAPPDATA%\Nibbler, the model files from Hugging Face (45 GB)
#   install.ps1 -Target D:\Nibbler       another folder
#   install.ps1 -Source E:\LLM [-Link]   model files from a folder (found by file name, checked by sha256);
#                                        -Link: hard links instead of copies when the folder is on the same drive
#   install.ps1 -Checkpoint radixark     which quantized checkpoint (models.json "checkpoints": nvidia, the default, or
#                                        radixark); without it the one already installed is kept
#   install.ps1 -Port 8086               the server's port (kept in settings.json)
#   install.ps1 -NoShortcuts             no Start Menu or desktop shortcuts; -DesktopShortcuts: Start/Stop on the desktop
#   install.ps1 -Autostart               start Nibbler (minimized) when this user signs in to Windows; asked otherwise
#   install.ps1 -Unattended              ask nothing, take the defaults
#   install.ps1 -Verify                  hash every model file again (a rerun trusts files it checked before)
#   install.ps1 -Force                   install even when a check of this PC fails
#   -MinRamGB / -MinShareGB / -MinDiskGB / -MinDriver   the limits of the checks (for tests)
param(
    [string]$Target = '',
    [string]$Source = '',
    [switch]$Link,
    [string]$Checkpoint = '',
    [int]$Port = 0,
    [switch]$NoShortcuts,
    [switch]$DesktopShortcuts,
    [switch]$Autostart,
    [switch]$Unattended,
    [switch]$Verify,
    [switch]$Force,
    [double]$MinRamGB = 120,
    [double]$MinShareGB = 32,
    [double]$MinDiskGB = 50,
    [string]$MinDriver = '616.41'
)

$ErrorActionPreference = 'Continue'
$Here = $PSScriptRoot
$HfBase = 'https://huggingface.co'
$VcRedistUrl = 'https://aka.ms/vc14/vc_redist.arm64.exe'
$Defaults = [ordered]@{ port = 8085; ctx = 196608; slots = 8; listen = '127.0.0.1'; apiKey = '' }
# Copied to the install folder (uninstall.ps1 removes the same list). The first ones must be in the package.
$Required = @('start-nibbler.ps1', 'stop-nibbler.ps1', 'banner.ps1', 'Start Nibbler.cmd', 'Stop Nibbler.cmd',
              'uninstall.ps1', 'Uninstall Nibbler.cmd', 'models.json', 'LICENSE', 'THIRD-PARTY-NOTICES.md')
$Optional = @('package.json', 'INSTALL.txt', 'nibbler.ico')

function Say([string]$Text, [string]$Color = 'Gray') { Write-Host $Text -ForegroundColor $Color }
function GB([double]$Bytes) { '{0:N1} GB' -f ($Bytes / 1GB) }
function Stop-Install([string]$Text) { Say $Text Red; exit 1 }

$CanAsk = -not $Unattended
try { if ([Console]::IsInputRedirected) { $CanAsk = $false } } catch { }
function Ask([string]$Question, [bool]$Default) {
    if (-not $CanAsk) { return $Default }
    $hint = if ($Default) { '[Y/n]' } else { '[y/N]' }
    try { $a = Read-Host "$Question $hint" } catch { return $Default }
    if ([string]::IsNullOrWhiteSpace($a)) { return $Default }
    return $a.Trim().ToLowerInvariant().StartsWith('y')
}

# ---- Native helpers: the GPU's memory share (DXGI) and hard links ------------------------------------------------
$NativeSource = @'
using System;
using System.Runtime.InteropServices;
namespace NibblerSetup {
  [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
  public struct AdapterDesc1 {
    [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 128)] public string Description;
    public uint VendorId, DeviceId, SubSysId, Revision;
    public UIntPtr DedicatedVideoMemory, DedicatedSystemMemory, SharedSystemMemory;
    public uint LuidLow; public int LuidHigh; public uint Flags;
  }
  [ComImport, Guid("29038f61-3839-4626-91fd-086879011a05"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
  interface IAdapter1 {
    void SetPrivateData(); void SetPrivateDataInterface(); void GetPrivateData(); void GetParent();
    void EnumOutputs(); void GetDesc(); void CheckInterfaceSupport();
    [PreserveSig] int GetDesc1(out AdapterDesc1 desc);
  }
  [ComImport, Guid("770aae78-f26f-4dba-a829-253c83d1b387"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
  interface IFactory1 {
    void SetPrivateData(); void SetPrivateDataInterface(); void GetPrivateData(); void GetParent();
    void EnumAdapters(); void MakeWindowAssociation(); void GetWindowAssociation(); void CreateSwapChain();
    void CreateSoftwareAdapter();
    [PreserveSig] int EnumAdapters1(uint index, out IAdapter1 adapter);
  }
  public static class Native {
    [DllImport("dxgi.dll")] static extern int CreateDXGIFactory1(ref Guid riid, [MarshalAs(UnmanagedType.Interface)] out IFactory1 f);
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    static extern bool CreateHardLinkW(string link, string existing, IntPtr security);
    // The largest dedicated video memory of an adapter with this PCI vendor id (0x10de NVIDIA), in bytes; 0: none.
    public static ulong DedicatedMemory(uint vendor) {
      ulong best = 0; Guid g = typeof(IFactory1).GUID; IFactory1 f;
      if (CreateDXGIFactory1(ref g, out f) != 0) return 0;
      for (uint i = 0; i < 16; i++) {
        IAdapter1 a;
        if (f.EnumAdapters1(i, out a) != 0) break;
        AdapterDesc1 d;
        if (a.GetDesc1(out d) == 0 && d.VendorId == vendor && d.DedicatedVideoMemory.ToUInt64() > best) best = d.DedicatedVideoMemory.ToUInt64();
        Marshal.ReleaseComObject(a);
      }
      Marshal.ReleaseComObject(f);
      return best;
    }
    public static bool HardLink(string link, string existing) { return CreateHardLinkW(link, existing, IntPtr.Zero); }
  }
}
'@
function Initialize-Native {
    if ('NibblerSetup.Native' -as [type]) { return $true }
    try { Add-Type -TypeDefinition $NativeSource -ErrorAction Stop; return $true } catch { return $false }
}

# ---- Hashing and copying ------------------------------------------------------------------------------------------
function New-Sha256 {
    # Windows PowerShell's default SHA256 is the managed one, 3x slower than the system's (Cng)
    if ($PSVersionTable.PSEdition -eq 'Desktop') { return (New-Object System.Security.Cryptography.SHA256Cng) }
    return [System.Security.Cryptography.SHA256]::Create()
}
# Reads $From in 8 MB blocks (and writes them to $To if given); returns the sha256 as lower-case hex.
function Invoke-HashCopy([string]$From, [string]$To, [string]$Activity) {
    $alg = New-Sha256
    $buf = New-Object byte[] (8MB)
    $in = [IO.File]::Open($From, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::Read)
    $out = $null
    try {
        if ($To) { $out = [IO.File]::Open($To, [IO.FileMode]::Create, [IO.FileAccess]::Write, [IO.FileShare]::None) }
        $len = $in.Length; $done = 0L
        $tick = [Diagnostics.Stopwatch]::StartNew(); $clock = [Diagnostics.Stopwatch]::StartNew()
        while (($n = $in.Read($buf, 0, $buf.Length)) -gt 0) {
            [void]$alg.TransformBlock($buf, 0, $n, $null, 0)
            if ($out) { $out.Write($buf, 0, $n) }
            $done += $n
            if ($tick.ElapsedMilliseconds -ge 500) {
                $rate = $done / 1MB / [Math]::Max(0.001, $clock.Elapsed.TotalSeconds)
                Write-Progress -Activity $Activity -Status ('{0} of {1}, {2:N0} MB/s' -f (GB $done), (GB $len), $rate) `
                    -PercentComplete ([int](100 * $done / [Math]::Max([int64]1, $len)))
                $tick.Restart()
            }
        }
        [void]$alg.TransformFinalBlock($buf, 0, 0)
    } finally {
        $in.Dispose()
        if ($out) { $out.Dispose() }
        Write-Progress -Activity $Activity -Completed
    }
    return ([BitConverter]::ToString($alg.Hash) -replace '-', '').ToLowerInvariant()
}
function Get-FullPath([string]$Path) { $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path) }
function Test-SameVolume([string]$A, [string]$B) {
    [IO.Path]::GetPathRoot((Get-FullPath $A)).TrimEnd('\') -eq [IO.Path]::GetPathRoot((Get-FullPath $B)).TrimEnd('\')
}
function New-HardLink([string]$NewLink, [string]$Existing) {
    if (Initialize-Native) { return [NibblerSetup.Native]::HardLink($NewLink, $Existing) }
    try { New-Item -ItemType HardLink -Path $NewLink -Value $Existing -ErrorAction Stop | Out-Null; return $true } catch { return $false }
}
function Write-Text([string]$Path, [string]$Text) { [IO.File]::WriteAllText($Path, $Text, (New-Object Text.UTF8Encoding $false)) }

# ---- The package ---------------------------------------------------------------------------------------------------
Say ''
Say 'Nibbler setup' White
$Package = $null
if (Test-Path -LiteralPath (Join-Path $Here 'package.json')) {
    try { $Package = Get-Content -Raw -LiteralPath (Join-Path $Here 'package.json') | ConvertFrom-Json } catch { }
}
# bin\: nibbler.exe and any DLL it needs (package.json's bin; none today); without one of them Windows does not start
# nibbler.exe at all
$BinFiles = @('nibbler.exe')
if ($Package -and $Package.bin) { $BinFiles += @($Package.bin | ForEach-Object { [string]$_ } | Where-Object { $_ -match '^[^\\/:*?"<>|]+$' -and $_ -ne 'nibbler.exe' }) }
$missing = @($Required | Where-Object { -not (Test-Path -LiteralPath (Join-Path $Here $_)) })
$missing += @($BinFiles | Where-Object { -not (Test-Path -LiteralPath (Join-Path $Here "bin\$_")) } | ForEach-Object { "bin\$_" })
if ($missing.Count) {
    Stop-Install ("This folder is not a complete Nibbler package; missing: {0}. Unpack the whole zip and run Install Nibbler.cmd from it." -f ($missing -join ', '))
}
try { $Manifest = Get-Content -Raw -LiteralPath (Join-Path $Here 'models.json') | ConvertFrom-Json } catch { Stop-Install "models.json: $($_.Exception.Message)" }
$Files = @($Manifest.files)
if (-not $Target) { $Target = Join-Path $env:LOCALAPPDATA 'Nibbler' }
$TargetFull = (Get-FullPath $Target).TrimEnd('\')
$ModelsDir = Join-Path $TargetFull 'models'
# The checkpoint: models.json's "checkpoints" offers more than one for the folder checkpoints.dir ("files" lists the
# first one for installers that do not know the choice). -Checkpoint, else the one whose files are already there,
# else checkpoints.default. Its files replace those of checkpoints.dir in "files".
$Choice = $null
if ($Manifest.checkpoints) {
    $cp = $Manifest.checkpoints
    $choices = @($cp.choices)
    $complete = @($choices | Where-Object {
        @($_.files | Where-Object {
            $i = Get-Item -LiteralPath (Join-Path $ModelsDir ("{0}\{1}" -f $_.dir, $_.name)) -ErrorAction SilentlyContinue
            -not ($i -and $i.Length -eq [int64]$_.size) }).Count -eq 0 })
    if ($Checkpoint) {
        $Choice = $choices | Where-Object { $_.id -eq $Checkpoint } | Select-Object -First 1
        if (-not $Choice) { Stop-Install ("-Checkpoint {0}: models.json offers {1}" -f $Checkpoint, (($choices | ForEach-Object { $_.id }) -join ', ')) }
    } elseif ($complete.Count) { $Choice = $complete[0] }
    else { $Choice = $choices | Where-Object { $_.id -eq $cp.default } | Select-Object -First 1 }
    if ($Choice) { $Files = @($Files | Where-Object { $_.dir -ne $cp.dir }) + @($Choice.files) }
} elseif ($Checkpoint) { Stop-Install "-Checkpoint: this package's models.json offers no choice of checkpoint" }
$TotalBytes = [int64]0; foreach ($f in $Files) { $TotalBytes += [int64]$f.size }
if ($Package) { Say ("Version {0}, into {1}" -f $Package.version, $TargetFull) } else { Say "Into $TargetFull" }

# Model files in -Source, by file name (only those with the right size are candidates)
$SourceIndex = @{}
if ($Source) {
    if (-not (Test-Path -LiteralPath $Source -PathType Container)) { Stop-Install "-Source: no folder $Source" }
    $wanted = @{}; foreach ($f in $Files) { $wanted[[string]$f.name] = $true }
    Say "Looking for the model files under $Source ..."
    Get-ChildItem -LiteralPath $Source -Recurse -File -Force -ErrorAction SilentlyContinue |
        Where-Object { $wanted.ContainsKey($_.Name) -and -not $_.FullName.StartsWith($TargetFull + '\', [StringComparison]::OrdinalIgnoreCase) } |
        ForEach-Object {
            if (-not $SourceIndex.ContainsKey($_.Name)) { $SourceIndex[$_.Name] = New-Object System.Collections.ArrayList }
            [void]$SourceIndex[$_.Name].Add($_)
        }
}
function Get-Candidates($F) {
    $list = @()
    if ($F.source -is [string] -and $F.source -eq 'bundled') {
        $b = Join-Path $Here ("models\{0}\{1}" -f $F.dir, $F.name)
        if (Test-Path -LiteralPath $b) { $list += Get-Item -LiteralPath $b }
    }
    if ($SourceIndex.ContainsKey([string]$F.name)) { $list += @($SourceIndex[[string]$F.name] | Where-Object { $_.Length -eq [int64]$F.size }) }
    return $list
}

# ---- Checks of this PC (nothing is written before they pass) ------------------------------------------------------
$Checks = New-Object System.Collections.ArrayList
function Add-Check([string]$Name, [bool]$Ok, [string]$Value, [string]$Fix) {
    [void]$Checks.Add([pscustomobject]@{ Name = $Name; Ok = $Ok; Value = $Value; Fix = $Fix })
}
Say ''
Say 'Checking this PC' White

# Windows on Arm (Win32_Processor.Architecture 12; the shell itself may run emulated)
$archNames = @{ 0 = 'x86'; 5 = 'ARM'; 9 = 'x64'; 12 = 'ARM64' }
$arch = (Get-CimInstance Win32_Processor -ErrorAction SilentlyContinue | Select-Object -First 1).Architecture
$archText = if ($null -ne $arch -and $archNames.ContainsKey([int]$arch)) { $archNames[[int]$arch] } else { "unknown ($arch)" }
Add-Check 'Windows on Arm' ($archText -eq 'ARM64') $archText 'Nibbler runs only on Windows 11 on Arm laptops with the NVIDIA N1X (RTX Spark) GPU.'

# The GPU and its driver, from nvidia-smi (it also lists an "NVIDIA NPU" without a compute capability)
$smi = (Get-Command nvidia-smi -ErrorAction SilentlyContinue | Select-Object -First 1).Source
if (-not $smi) { $p = Join-Path $env:SystemRoot 'System32\nvidia-smi.exe'; if (Test-Path $p) { $smi = $p } }
$gpu = $null; $seen = @()
if ($smi) {
    $rows = & $smi '--query-gpu=name,compute_cap,driver_version,memory.total' '--format=csv,noheader,nounits' 2>$null
    foreach ($r in @($rows)) {
        if ([string]$r -match '^(.*),\s*([^,]*),\s*([^,]*),\s*([^,]*)$') {
            $g = [pscustomobject]@{ Name = $Matches[1].Trim(); Cap = $Matches[2].Trim(); Driver = $Matches[3].Trim(); MiB = $Matches[4].Trim() }
            $seen += "$($g.Name) ($($g.Cap))"
            if (-not $gpu -and $g.Cap -eq '12.1') { $gpu = $g }
        }
    }
}
$driverFix = "Install the NVIDIA graphics driver $MinDriver or newer: NVIDIA app > Drivers, or https://www.nvidia.com/drivers"
if (-not $smi) {
    Add-Check 'NVIDIA GPU' $false 'nvidia-smi not found' $driverFix
} elseif (-not $gpu) {
    $v = if ($seen.Count) { 'found: ' + ($seen -join '; ') } else { 'nvidia-smi lists no GPU' }
    Add-Check 'NVIDIA GPU' $false $v 'Nibbler needs the NVIDIA N1X GPU (compute capability 12.1).'
} else {
    Add-Check 'NVIDIA GPU' $true "$($gpu.Name), compute capability $($gpu.Cap)" ''
    $dv = $null
    $okDrv = [version]::TryParse($gpu.Driver, [ref]$dv) -and $dv -ge [version]$MinDriver
    Add-Check 'NVIDIA driver' $okDrv "$($gpu.Driver) (needs $MinDriver or newer)" "Update the NVIDIA driver to $MinDriver or newer: NVIDIA app > Drivers, or https://www.nvidia.com/drivers"
}

# The GPU's memory share: DXGI's dedicated video memory of the NVIDIA adapter; nvidia-smi's memory.total agrees
$share = [double]0; $shareFrom = ''
if (Initialize-Native) { $share = [double][NibblerSetup.Native]::DedicatedMemory(0x10de); $shareFrom = 'DXGI' }
if ($share -le 0 -and $gpu -and $gpu.MiB -match '^\d+$') { $share = [double]$gpu.MiB * 1MB; $shareFrom = 'nvidia-smi' }
# installed memory: the modules (Windows itself sees only what the GPU share leaves)
$ram = [double](Get-CimInstance Win32_PhysicalMemory -ErrorAction SilentlyContinue | Measure-Object -Property Capacity -Sum).Sum
if ($ram -le 0) { $ram = [double](Get-CimInstance Win32_ComputerSystem -ErrorAction SilentlyContinue).TotalPhysicalMemory + $share }
Add-Check 'Memory' ($ram -ge $MinRamGB * 1GB) ("{0} installed (needs {1:N0} GB)" -f (GB $ram), $MinRamGB) `
    ("Nibbler needs at least {0:N0} GB of memory (the 128 GB model of the laptop); this one has {1}." -f $MinRamGB, (GB $ram))
# DXGI reports a few MB less than the share set in the NVIDIA app
Add-Check 'GPU memory share' ($share + 256MB -ge $MinShareGB * 1GB) ("{0} (needs {1:N0} GB; from {2})" -f (GB $share), $MinShareGB, $(if ($shareFrom) { $shareFrom } else { 'nowhere' })) `
    ("Give the GPU at least {0:N0} GB: NVIDIA app > System > Advanced > GPU memory, then restart Windows if it asks." -f $MinShareGB)

# The Visual C++ runtime, if this build of nibbler.exe needs it (package.json says so)
if ($Package -and $Package.vcRuntime) {
    $need = [version]([string]$Package.vcRuntime)
    $rt = Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\ARM64' -ErrorAction SilentlyContinue
    $have = $null
    if ($rt -and $rt.Installed -eq 1) { $have = [version]('{0}.{1}.{2}' -f $rt.Major, $rt.Minor, $rt.Bld) }
    $haveText = if ($have) { "$have" } else { 'not installed' }
    Add-Check 'Visual C++ runtime (ARM64)' ($have -and $have -ge $need) "$haveText (needs $need or newer)" `
        "Install the Microsoft Visual C++ Redistributable for ARM64: $VcRedistUrl"
}

# Free disk space on the target's drive, minus what is already there (or will be a hard link)
$present = [int64]0
foreach ($f in $Files) {
    $d = Join-Path $ModelsDir ("{0}\{1}" -f $f.dir, $f.name)
    $i = Get-Item -LiteralPath $d -ErrorAction SilentlyContinue
    $pi = Get-Item -LiteralPath "$d.part" -ErrorAction SilentlyContinue
    if ($i -and $i.Length -eq [int64]$f.size) { $present += $i.Length }
    elseif ($Link -and @(Get-Candidates $f | Where-Object { Test-SameVolume $_.FullName $TargetFull }).Count) { $present += [int64]$f.size }
    elseif ($pi) { $present += [Math]::Min($pi.Length, [int64]$f.size) }
}
$needBytes = [Math]::Max([double]0, $MinDiskGB * 1GB - $present)
try {
    $drive = New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($TargetFull))
    $free = [double]$drive.AvailableFreeSpace
    Add-Check 'Free disk space' ($free -ge $needBytes) ("{0} free on {1} (needs {2}; {3} of model files already there)" -f (GB $free), $drive.Name, (GB $needBytes), (GB $present)) `
        ("Free {0} on {1}, or install to another drive: install.ps1 -Target D:\Nibbler" -f (GB ($needBytes - $free)), $drive.Name)
} catch {
    Add-Check 'Free disk space' $true "could not read the free space of $TargetFull" ''
}

$failed = @($Checks | Where-Object { -not $_.Ok })
foreach ($c in $Checks) {
    if ($c.Ok) { Say ("  [ok]   {0}: {1}" -f $c.Name, $c.Value) Green }
    else {
        Say ("  [FAIL] {0}: {1}" -f $c.Name, $c.Value) Red
        Say ("         fix: {0}" -f $c.Fix) Yellow
    }
}
if ($failed.Count) {
    if (-not $Force) { Stop-Install ("{0} check(s) failed; nothing was changed. (-Force installs anyway.)" -f $failed.Count) }
    Say ("{0} check(s) failed; going on because of -Force." -f $failed.Count) Yellow
}

# ---- The program --------------------------------------------------------------------------------------------------
Say ''
Say 'Program' White
$binTo = Join-Path $TargetFull 'bin'
$exeTo = Join-Path $binTo 'nibbler.exe'
# bin\ in this order: the DLLs, then nibbler.exe, so a server started meanwhile never lacks one
$binFrom = @(Get-ChildItem -LiteralPath (Join-Path $Here 'bin') -File | Sort-Object @{ Expression = { $_.Name -eq 'nibbler.exe' } }, Name)
$running = @(Get-Process nibbler -ErrorAction SilentlyContinue | Where-Object { $_.Path -and $_.Path -eq $exeTo })
if ($running.Count -and (Test-Path -LiteralPath $exeTo)) {
    # Windows keeps a running program's exe and the DLLs it loaded from being replaced: a rerun over a running server
    # goes on only when every file of bin\ is this version's already
    $differ = @($binFrom | Where-Object {
        $t = Get-Item -LiteralPath (Join-Path $binTo $_.Name) -ErrorAction SilentlyContinue
        -not $t -or $t.Length -ne $_.Length -or
            (Invoke-HashCopy $_.FullName '' "Comparing $($_.Name)") -ne (Invoke-HashCopy $t.FullName '' "Comparing $($_.Name)")
    })
    if ($differ.Count) { Stop-Install "Nibbler is running from $TargetFull (PID $($running[0].Id)). Stop it first (Start Menu > Nibbler > Stop Nibbler), then run the installer again." }
}
foreach ($d in @($TargetFull, $binTo, $ModelsDir, (Join-Path $TargetFull 'logs'))) {
    New-Item -ItemType Directory -Force -Path $d -ErrorAction Stop | Out-Null
}
# Copy-Item -Force, a few tries: a virus scanner may hold a file it has just seen open for a moment
function Copy-ProgramFile([string]$From, [string]$To) {
    for ($try = 1; ; $try++) {
        try { Copy-Item -LiteralPath $From -Destination $To -Force -ErrorAction Stop; break }
        catch {
            if ($try -ge 5) { Stop-Install ("Could not write {0}: {1} Close the program that has it open, then run the installer again." -f $To, $_.Exception.Message) }
            Start-Sleep -Milliseconds 500
        }
    }
    Unblock-File -LiteralPath $To -ErrorAction SilentlyContinue   # a zip from the internet marks every file
}
$copied = 0
if (-not $running.Count) {   # running: every file of bin\ is this version's (checked above)
    foreach ($b in $binFrom) { Copy-ProgramFile $b.FullName (Join-Path $binTo $b.Name); $copied++ }
    # bin\ holds this version's files only: a DLL an older version shipped would just take room
    $keep = @{}; foreach ($b in $binFrom) { $keep[$b.Name] = $true }
    foreach ($x in @(Get-ChildItem -LiteralPath $binTo -File -ErrorAction SilentlyContinue | Where-Object { -not $keep.ContainsKey($_.Name) })) {
        Remove-Item -LiteralPath $x.FullName -Force -ErrorAction SilentlyContinue
        if (Test-Path -LiteralPath $x.FullName) { Say "  note     bin\$($x.Name) is not part of this version and could not be removed" Yellow }
        else { Say "  removed  bin\$($x.Name) (not part of this version)" }
    }
}
foreach ($n in $Required + $Optional) {
    $from = Join-Path $Here $n
    if (-not (Test-Path -LiteralPath $from)) { continue }
    Copy-ProgramFile $from (Join-Path $TargetFull $n)
    $copied++
}
Say "  $copied files in $TargetFull"

# settings.json: the server's defaults for start-nibbler.ps1; a rerun keeps what is there and adds what is missing
$settingsFile = Join-Path $TargetFull 'settings.json'
$settings = [ordered]@{}
foreach ($k in $Defaults.Keys) { $settings[$k] = $Defaults[$k] }
if (Test-Path -LiteralPath $settingsFile) {
    try {
        $old = Get-Content -Raw -LiteralPath $settingsFile | ConvertFrom-Json -ErrorAction Stop
        foreach ($p in $old.PSObject.Properties) { $settings[$p.Name] = $p.Value }
    } catch {
        Copy-Item -LiteralPath $settingsFile -Destination "$settingsFile.bad" -Force
        Say "  settings.json was not valid JSON (kept as settings.json.bad); writing the defaults" Yellow
    }
}
if ($Port -gt 0) { $settings['port'] = $Port }
Write-Text $settingsFile (($settings | ConvertTo-Json) + "`r`n")
Say ("  settings.json: port {0}, context {1}, {2} slots, listening on {3}{4}" -f $settings.port, $settings.ctx, $settings.slots, $settings.listen, $(if ($settings.apiKey) { ', with an API key' } else { '' }))

# ---- The model files ----------------------------------------------------------------------------------------------
Say ''
Say ("Model files ({0} files, {1})" -f $Files.Count, (GB $TotalBytes)) White
if ($Choice) { Say ("  checkpoint {0} ({1}); another: install.ps1 -Checkpoint <{2}>" -f $Choice.name, $Choice.id, (($Manifest.checkpoints.choices | ForEach-Object { $_.id }) -join '|')) }
$CacheFile = Join-Path $ModelsDir '.verified.json'
$Cache = @{}
if (Test-Path -LiteralPath $CacheFile) {
    try { (Get-Content -Raw -LiteralPath $CacheFile | ConvertFrom-Json).PSObject.Properties | ForEach-Object { $Cache[$_.Name] = $_.Value } } catch { }
}
function Test-Cached([string]$Key, $Item, [string]$Sha) {
    $c = $Cache[$Key]
    return [bool]($c -and $c.sha256 -eq $Sha -and [string]$c.size -eq [string]$Item.Length -and [string]$c.mtime -eq [string]$Item.LastWriteTimeUtc.Ticks)
}
function Set-Cached([string]$Key, [string]$Path, [string]$Sha) {
    $i = Get-Item -LiteralPath $Path
    $Cache[$Key] = [pscustomobject]@{ size = [string]$i.Length; mtime = [string]$i.LastWriteTimeUtc.Ticks; sha256 = $Sha }
}
function Save-Cache {
    $o = [ordered]@{}
    foreach ($k in ($Cache.Keys | Sort-Object)) { $o[$k] = $Cache[$k] }
    Write-Text $CacheFile (($o | ConvertTo-Json) + "`r`n")
}

# A file from disk: a hard link (-Link, same drive) or a copy, hashed on the way; $false if its sha256 differs
function Get-FromFile([string]$From, [string]$Dest, [string]$Sha, [string]$Key) {
    $linked = $false
    if ($Link) {
        if (Test-SameVolume $From $Dest) {
            $linked = New-HardLink $Dest $From
            if (-not $linked) { Say "  note     hard link failed for $Key; copying" Yellow }
        } else { Say "  note     $From is on another drive; copying" Yellow }
    }
    $temp = "$Dest.part"
    try {
        if ($linked) { $h = Invoke-HashCopy $Dest '' "Checking $Key" } else { $h = Invoke-HashCopy $From $temp "Copying $Key" }
    } catch {
        Say "  error    $Key from ${From}: $($_.Exception.Message)" Red
        Remove-Item -LiteralPath $temp -Force -ErrorAction SilentlyContinue
        if ($linked) { Remove-Item -LiteralPath $Dest -Force -ErrorAction SilentlyContinue }
        return $false
    }
    if ($h -ne $Sha) {
        Say "  skip     $From (sha256 differs)" Yellow
        if ($linked) { Remove-Item -LiteralPath $Dest -Force } else { Remove-Item -LiteralPath $temp -Force }
        return $false
    }
    if (-not $linked) { Move-Item -LiteralPath $temp -Destination $Dest -Force }
    Say ("  {0} {1}" -f $(if ($linked) { 'linked  ' } else { 'copied  ' }), $Key) Green
    return $true
}

# curl.exe (part of Windows) when BITS cannot work; it resumes a partial .part with -C -
function Invoke-Curl([string]$Url, [string]$Part, [string]$Key, [int64]$Size) {
    $curl = Join-Path $env:SystemRoot 'System32\curl.exe'
    if (-not (Test-Path $curl)) { Say "  error    $Key`: no BITS and no curl.exe to download with" Red; return $false }
    Say "  download $Key with curl.exe"
    & $curl -L --fail --retry 5 --retry-delay 5 -C - -o $Part $Url
    $i = Get-Item -LiteralPath $Part -ErrorAction SilentlyContinue
    if ($i -and $i.Length -eq $Size) { return $true }
    Say "  error    $Key`: curl.exe stopped (exit $LASTEXITCODE); run the installer again to resume" Red
    return $false
}

# BITS, in the foreground with its progress bar; a transfer left by an interrupted run is resumed. BITS keeps the
# partial data in its own temporary file and names the .part only when the transfer is complete.
function Invoke-Download([string]$Url, [string]$Part, [string]$Key, [int64]$Size) {
    $pi = Get-Item -LiteralPath $Part -ErrorAction SilentlyContinue
    if ($pi -and $pi.Length -lt $Size) { return (Invoke-Curl $Url $Part $Key $Size) }   # curl's partial file
    if ($pi) { Remove-Item -LiteralPath $Part -Force }
    if (-not (Get-Command Start-BitsTransfer -ErrorAction SilentlyContinue)) { return (Invoke-Curl $Url $Part $Key $Size) }
    $name = "Nibbler $Key"
    $job = $null
    foreach ($j in @(Get-BitsTransfer -ErrorAction SilentlyContinue | Where-Object { $_.DisplayName -eq $name })) {
        $mine = @($j.FileList | Where-Object { $_.LocalName -eq $Part -and $_.RemoteName -eq $Url }).Count -gt 0
        if ($mine -and -not $job -and "$($j.JobState)" -ne 'Cancelled') { $job = $j }
        else { Remove-BitsTransfer -BitsJob $j -ErrorAction SilentlyContinue }
    }
    try {
        if ($job) {
            Say ("  resume   {0} ({1} of {2} there, {3})" -f $Key, (GB $job.BytesTransferred), (GB $Size), $job.JobState)
            if ("$($job.JobState)" -eq 'Transferred') { Complete-BitsTransfer -BitsJob $job -ErrorAction Stop }
            else { Resume-BitsTransfer -BitsJob $job -ErrorAction Stop }   # waits with progress and completes the job
        } else {
            Say ("  download {0} ({1})" -f $Key, (GB $Size))
            Start-BitsTransfer -Source $Url -Destination $Part -DisplayName $name -Description "$Key, $(GB $Size)" `
                -Priority Foreground -RetryInterval 60 -RetryTimeout 600 -ErrorAction Stop
        }
    } catch {
        Say "  BITS     $Key`: $($_.Exception.Message)" Yellow
        Get-BitsTransfer -ErrorAction SilentlyContinue | Where-Object { $_.DisplayName -eq $name } |
            Remove-BitsTransfer -ErrorAction SilentlyContinue
        return (Invoke-Curl $Url $Part $Key $Size)
    }
    $pi = Get-Item -LiteralPath $Part -ErrorAction SilentlyContinue
    if ($pi -and $pi.Length -eq $Size) { return $true }
    Say ("  error    {0}: the download has {1} bytes, expected {2}" -f $Key, $(if ($pi) { $pi.Length } else { 0 }), $Size) Red
    Remove-Item -LiteralPath $Part -Force -ErrorAction SilentlyContinue
    return $false
}

function Get-FromWeb($F, [string]$Dest, [string]$Sha, [string]$Key) {
    $url = '{0}/{1}/resolve/{2}/{3}' -f $HfBase, $F.source.repo, $F.source.commit, $F.source.path
    $part = "$Dest.part"
    if (-not (Invoke-Download $url $part $Key ([int64]$F.size))) { return $false }
    $h = Invoke-HashCopy $part '' "Checking $Key"
    if ($h -ne $Sha) {
        Say "  BAD      $Key`: the download has sha256 $h, expected $Sha; deleted it" Red
        Remove-Item -LiteralPath $part -Force
        return $false
    }
    Move-Item -LiteralPath $part -Destination $Dest -Force
    Say "  fetched  $Key" Green
    return $true
}

$Bad = @(); $counts = @{ kept = 0; got = 0 }
foreach ($f in $Files) {
    $key = '{0}/{1}' -f $f.dir, $f.name
    $dir = Join-Path $ModelsDir $f.dir
    $dest = Join-Path $dir $f.name
    $sha = ([string]$f.sha256).ToLowerInvariant()
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $item = Get-Item -LiteralPath $dest -ErrorAction SilentlyContinue
    if ($item) {
        if ($item.Length -eq [int64]$f.size) {
            if (-not $Verify -and (Test-Cached $key $item $sha)) { Say "  ok       $key (checked before)" Green; $counts.kept++; continue }
            $h = Invoke-HashCopy $dest '' "Checking $key"
            if ($h -eq $sha) { Set-Cached $key $dest $sha; Say "  ok       $key" Green; $counts.kept++; continue }
            Say "  replace  $key (sha256 differs from this version's file)" Yellow
        } else { Say ("  replace  {0} ({1} bytes, this version's file has {2})" -f $key, $item.Length, $f.size) Yellow }
        Remove-Item -LiteralPath $dest -Force
        $Cache.Remove($key)
    }
    $got = $false
    $cands = @(Get-Candidates $f)
    foreach ($c in $cands) { if (Get-FromFile $c.FullName $dest $sha $key) { $got = $true; break } }
    if (-not $got) {
        if ($f.source -is [string]) {
            Say ("  MISSING  {0}: not in this package's models folder{1}" -f $key, $(if ($Source) { ' nor under -Source' } else { '' })) Red
        } else {
            if ($Source) { Say ("  note     {0}: {1} under -Source; downloading it" -f $key, $(if ($cands.Count) { 'no good copy' } else { 'not' })) Yellow }
            $got = Get-FromWeb $f $dest $sha $key
        }
    }
    if ($got) { Set-Cached $key $dest $sha; $counts.got++ } else { $Bad += $key }
    Save-Cache
}
# The server loads every *.safetensors in these folders: anything else there (an older version's file, the other
# checkpoint's shards) must go, but only once every file of this one is in place, so a failed download or switch
# leaves the files that worked (as the app's ModelInstaller does)
$known = @{}; foreach ($f in $Files) { $known[('{0}\{1}' -f $f.dir, $f.name).ToLowerInvariant()] = $true }
foreach ($d in @($Files | Where-Object { $Bad.Count -eq 0 } | ForEach-Object { [string]$_.dir } | Sort-Object -Unique)) {
    foreach ($x in @(Get-ChildItem -LiteralPath (Join-Path $ModelsDir $d) -File -ErrorAction SilentlyContinue |
                     Where-Object { $_.Name -like '*.safetensors' -or $_.Name -like '*.safetensors.part' })) {
        $rel = ('{0}\{1}' -f $d, $x.Name).ToLowerInvariant()
        if (-not $known.ContainsKey($rel) -and -not $known.ContainsKey(($rel -replace '\.part$', ''))) {
            Remove-Item -LiteralPath $x.FullName -Force
            Say "  removed  $d/$($x.Name) (not part of this version; the server would load it)" Yellow
        }
    }
}
if ($Bad.Count -eq 0) {
    foreach ($k in @($Cache.Keys)) { if (-not $known.ContainsKey(($k -replace '/', '\').ToLowerInvariant())) { $Cache.Remove($k) } }
}
Save-Cache

# ---- Shortcuts ----------------------------------------------------------------------------------------------------
$Icon = Join-Path $TargetFull 'nibbler.ico'
function New-Shortcut([string]$Path, [string]$To, [string]$Description, [string]$Arguments = '', [int]$WindowStyle = 1) {
    $sh = New-Object -ComObject WScript.Shell
    $l = $sh.CreateShortcut($Path)
    $l.TargetPath = $To
    $l.Arguments = $Arguments
    $l.WorkingDirectory = $TargetFull
    $l.Description = $Description
    $l.WindowStyle = $WindowStyle            # 1 normal, 7 minimized
    if (Test-Path -LiteralPath $Icon) { $l.IconLocation = "$Icon,0" }
    $l.Save()
}
if (-not $NoShortcuts) {
    Say ''
    Say 'Shortcuts' White
    $menu = Join-Path ([Environment]::GetFolderPath('Programs')) 'Nibbler'
    New-Item -ItemType Directory -Force -Path $menu | Out-Null
    New-Shortcut (Join-Path $menu 'Start Nibbler.lnk') (Join-Path $TargetFull 'Start Nibbler.cmd') 'Start the Nibbler server'
    New-Shortcut (Join-Path $menu 'Stop Nibbler.lnk') (Join-Path $TargetFull 'Stop Nibbler.cmd') 'Stop the Nibbler server'
    New-Shortcut (Join-Path $menu 'Uninstall Nibbler.lnk') (Join-Path $TargetFull 'Uninstall Nibbler.cmd') 'Remove Nibbler'
    $urlIcon = if (Test-Path -LiteralPath $Icon) { "IconFile=$Icon`r`nIconIndex=0`r`n" } else { '' }
    Write-Text (Join-Path $menu 'Nibbler Dashboard.url') (("[InternetShortcut]`r`nURL=http://127.0.0.1:{0}/`r`n" -f $settings.port) + $urlIcon)
    Say "  Start Menu > Nibbler: Start Nibbler, Stop Nibbler, Nibbler Dashboard, Uninstall Nibbler"
    if ($DesktopShortcuts -or (Ask '  Put Start Nibbler and Stop Nibbler on the desktop?' $false)) {
        $desk = [Environment]::GetFolderPath('Desktop')
        New-Shortcut (Join-Path $desk 'Start Nibbler.lnk') (Join-Path $TargetFull 'Start Nibbler.cmd') 'Start the Nibbler server'
        New-Shortcut (Join-Path $desk 'Stop Nibbler.lnk') (Join-Path $TargetFull 'Stop Nibbler.cmd') 'Stop the Nibbler server'
        Say "  Desktop: Start Nibbler, Stop Nibbler"
    }
}
# Start at sign-in: Windows PowerShell (always there) runs start-nibbler.ps1 without a window of its own; the server's
# window opens minimized. Not "Start Nibbler.cmd": it waits for a key at the end. A rerun keeps what was chosen before;
# -NoShortcuts leaves it as it is.
$startup = Join-Path ([Environment]::GetFolderPath('Startup')) 'Start Nibbler.lnk'
$startScript = Join-Path $TargetFull 'start-nibbler.ps1'
# only a shortcut that starts this installation counts (one of another installation is replaced only when the user
# says yes or gives -Autostart)
$hadAutostart = (Test-Path -LiteralPath $startup) -and
    ((New-Object -ComObject WScript.Shell).CreateShortcut($startup).Arguments.IndexOf("`"$startScript`"", [StringComparison]::OrdinalIgnoreCase) -ge 0)
$autostartOn = $hadAutostart
if ($Autostart -or (-not $NoShortcuts -and (Ask '  Start Nibbler when you sign in to Windows? It then holds about 29 GB of GPU memory.' $hadAutostart))) {
    $ps = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
    New-Shortcut $startup $ps 'Start the Nibbler server at sign-in' `
        ('-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "{0}" -Minimized' -f $startScript) 7
    $autostartOn = $true
    Say "  Starts when you sign in (minimized): $startup"
} elseif ($hadAutostart -and -not $NoShortcuts) {
    Remove-Item -LiteralPath $startup -Force
    $autostartOn = $false
    Say "  No longer starts when you sign in (removed $startup)"
}

# ---- Done ---------------------------------------------------------------------------------------------------------
Say ''
if ($Bad.Count) {
    Say ("{0} model file(s) are missing or wrong: {1}" -f $Bad.Count, ($Bad -join ', ')) Red
    Say 'Run the installer again to retry: finished files are kept, and downloads resume.' Yellow
    exit 1
}
Say ("Nibbler is installed in {0} ({1} model files kept, {2} fetched)." -f $TargetFull, $counts.kept, $counts.got) Green
Say ("Start it: Start Menu > Nibbler > Start Nibbler, or `"{0}`". Dashboard: http://127.0.0.1:{1}/" -f (Join-Path $TargetFull 'Start Nibbler.cmd'), $settings.port)
if ($autostartOn) { Say 'It also starts by itself when you sign in to Windows (its window opens minimized).' }
exit 0
