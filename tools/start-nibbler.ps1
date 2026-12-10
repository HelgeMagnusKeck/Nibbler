# Starts the Nibbler server in its own window and waits until it answers.
# The window shows the server's output and stays open if the server ends (so an error stays
# readable); stop-nibbler.ps1 closes it. Runs in Windows PowerShell 5.1 and pwsh.
#   start-nibbler.ps1                  the newest build under build\, settings below
#   start-nibbler.ps1 -Build int17     the build in build\int17
#   start-nibbler.ps1 -Port 8086       another port (one server per port)
#   start-nibbler.ps1 -PromptK8 off    prompt chunks on the 4-bit weights like decoding (faster writing after short
#                                      prompts, ~6 % slower reading); on: the 8-bit prompt path; empty: the build's default
#   start-nibbler.ps1 -Minimized       the server window starts minimized (the installer's sign-in entry uses it)
# Installed by installer\install.ps1 (bin\nibbler.exe next to this script): that nibbler.exe, the model files in
# models\, the defaults from settings.json (the options above still win), the log in logs\nibbler-<port>.log.
param(
    [string]$Build = '',        # a folder under build\; empty: the newest build that has bin\nibbler.exe
    [int]$Port     = 8085,
    [int]$Ctx      = 196608,    # 192K: fits the Surface's 32 GB GPU share with 8 slots (about 28 GB)
    [int]$Slots    = 8,         # requests at once
    [string]$Listen = '127.0.0.1',   # 0.0.0.0 for the LAN (then also set an API key below)
    [string]$ApiKey = '',       # empty: no key
    [ValidateSet('', 'on', 'off')][string]$PromptK8 = '',  # NIBBLER_PROMPT_K8 for this server; empty: the build's default
    [switch]$Fake,              # tests only: the fake engine (no GPU, no weights; it still reads the tokenizer)
    [switch]$Minimized          # the server window starts minimized
)

$Repo = Split-Path -Parent $PSScriptRoot
$WaitSec = 90                   # the model loads in about 10-15 s
$Installed = Test-Path (Join-Path $PSScriptRoot 'bin\nibbler.exe')
function Q([string]$Text) { "'" + $Text.Replace("'", "''") + "'" }   # a PowerShell string literal for the window's command

# ---- Which nibbler.exe ------------------------------------------------------
if ($Installed) {
    # settings.json holds this installation's defaults; options given on the command line win
    $settingsFile = Join-Path $PSScriptRoot 'settings.json'
    if (Test-Path $settingsFile) {
        try { $s = Get-Content -Raw $settingsFile | ConvertFrom-Json -ErrorAction Stop }
        catch { Write-Host "settings.json is not valid JSON: $($_.Exception.Message)" -ForegroundColor Red; exit 1 }
        if (-not $PSBoundParameters.ContainsKey('Port') -and $s.port) { $Port = [int]$s.port }
        if (-not $PSBoundParameters.ContainsKey('Ctx') -and $s.ctx) { $Ctx = [int]$s.ctx }
        if (-not $PSBoundParameters.ContainsKey('Slots') -and $s.slots) { $Slots = [int]$s.slots }
        if (-not $PSBoundParameters.ContainsKey('Listen') -and $s.listen) { $Listen = [string]$s.listen }
        if (-not $PSBoundParameters.ContainsKey('ApiKey') -and $s.apiKey) { $ApiKey = [string]$s.apiKey }
    }
    if ($Build) { Write-Host "-Build is for the repository; this is an installation ($PSScriptRoot)." -ForegroundColor Red; exit 1 }
    $exe = Join-Path $PSScriptRoot 'bin\nibbler.exe'
    $models = Join-Path $PSScriptRoot 'models'
    $logDir = Join-Path $PSScriptRoot 'logs'
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null
    $log = Join-Path $logDir "nibbler-$Port.log"
    $buildName = 'installed'
    $pkg = Join-Path $PSScriptRoot 'package.json'
    if (Test-Path $pkg) { try { $buildName = 'version ' + (Get-Content -Raw $pkg | ConvertFrom-Json).version } catch { } }
} elseif ($Build) {
    $exe = Join-Path $Repo "build\$Build\bin\nibbler.exe"
    if (-not (Test-Path $exe)) { Write-Host "No nibbler.exe in build\$Build\bin." -ForegroundColor Red; exit 1 }
} else {
    $found = Get-ChildItem (Join-Path $Repo 'build') -Directory -ErrorAction SilentlyContinue |
        ForEach-Object { Get-Item (Join-Path $_.FullName 'bin\nibbler.exe') -ErrorAction SilentlyContinue } |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $found) { Write-Host "No build with bin\nibbler.exe under $Repo\build." -ForegroundColor Red; exit 1 }
    $exe = $found.FullName
}
if (-not $Installed) {
    $buildDir = Split-Path -Parent (Split-Path -Parent $exe)
    $log = Join-Path $buildDir "nibbler-$Port.log"
    $buildName = 'build ' + (Split-Path -Leaf $buildDir)
}

# ---- Already running? -------------------------------------------------------
$owner = Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue | Select-Object -First 1
if ($owner) {
    $p = Get-Process -Id $owner.OwningProcess -ErrorAction SilentlyContinue
    if ($p -and $p.ProcessName -eq 'nibbler') {
        Write-Host "Nibbler is already running on port $Port (PID $($p.Id), $($p.Path))." -ForegroundColor Yellow
        exit 0
    }
    Write-Host "Port $Port is in use by $($p.ProcessName) (PID $($owner.OwningProcess))." -ForegroundColor Red
    exit 1
}
# Other LLM servers hold GPU memory that Nibbler needs: say so, the log shows if it failed.
$others = @(Get-Process llama-server, basalt, nibbler -ErrorAction SilentlyContinue)
foreach ($o in $others) { Write-Host "Note: $($o.ProcessName) (PID $($o.Id)) is running and uses GPU memory." -ForegroundColor Yellow }

# ---- Start it in its own window -----------------------------------------------
$shell = if (Get-Command pwsh -ErrorAction SilentlyContinue) { 'pwsh' } else { 'powershell' }
$serverArgs = "--port $Port --ctx $Ctx --slots $Slots --host $Listen"
if ($ApiKey) { $serverArgs += " --api-key $(Q $ApiKey)" }
# the fake engine takes only the tokenizer's folder; the real one the models root (qwen4-nvfp4, dflash2, w4)
if ($Fake) { $serverArgs = '--fake ' + $serverArgs; if ($Installed) { $serverArgs += ' --model-dir ' + (Q (Join-Path $models 'qwen4-nvfp4')) } }
elseif ($Installed) { $serverArgs += ' --models ' + (Q $models) }
$title = "Nibbler server :$Port"
# The window's command: its title, the server with its output also in the log
# -PromptK8 sets NIBBLER_PROMPT_K8 in the server's window only; empty leaves whatever this shell has
$envSet = switch ($PromptK8) { 'on' { "`$env:NIBBLER_PROMPT_K8 = '1'; " } 'off' { "`$env:NIBBLER_PROMPT_K8 = '0'; " } default { '' } }
# On top of the window, like a login banner: the README's critter and logo (banner.ps1), then one line about this
# server. Only on the screen, not in the log; a banner that fails does not stop the server.
$ctxText = if ($Ctx % 1024 -eq 0) { "$($Ctx / 1024)K" } else { "$Ctx" }
$info = "port $Port  |  $ctxText context  |  $Slots slots  |  $buildName  |  $env:COMPUTERNAME"
if ($PromptK8) { $info += "  |  8-bit prompt path $PromptK8" }
if ($Fake) { $info += '  |  FAKE ENGINE' }
$banner = Join-Path $PSScriptRoot 'banner.ps1'
$cmd = $envSet + "`$Host.UI.RawUI.WindowTitle = '$title'; Set-Location $(Q (Split-Path -Parent $exe)); " +
       "try { & $(Q $banner) -Info $(Q $info) } catch { }; " +
       "& $(Q $exe) $serverArgs 2>&1 | ForEach-Object { `"`$_`" } | Tee-Object -FilePath $(Q $log)"
$enc = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($cmd))
Write-Host "Starting $exe"
Write-Host "  port $Port, context $Ctx, $Slots slots, listening on $Listen; log $log"
if ($PromptK8) { Write-Host "  8-bit prompt path: $PromptK8" }
$style = if ($Minimized) { 'Minimized' } else { 'Normal' }
$proc = Start-Process $shell -ArgumentList '-NoProfile', '-NoExit', '-ExecutionPolicy', 'Bypass', '-EncodedCommand', $enc -WindowStyle $style -PassThru

# ---- Wait until it answers ----------------------------------------------------
$t0 = Get-Date
while (((Get-Date) - $t0).TotalSeconds -lt $WaitSec) {
    Start-Sleep -Milliseconds 500
    try {
        $r = Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 "http://127.0.0.1:$Port/health"
        if ($r.StatusCode -eq 200) {
            Write-Host ("Nibbler is ready on port {0} after {1:N0} s." -f $Port, ((Get-Date) - $t0).TotalSeconds) -ForegroundColor Green
            Write-Host "Dashboard: http://127.0.0.1:$Port/"
            exit 0
        }
    } catch { }
    # the window stays open (-NoExit) when the server ends, so look for the server itself (after 15 s: a new
    # pwsh window can take several seconds to start the server when the machine is busy)
    if (((Get-Date) - $t0).TotalSeconds -gt 15 -and -not (Get-Process nibbler -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $exe })) {
        Write-Host "Nibbler ended while starting. The last lines of its log:" -ForegroundColor Red
        Get-Content $log -Tail 15 -ErrorAction SilentlyContinue | ForEach-Object { Write-Host "  $_" }
        exit 1
    }
    if ($proc.HasExited) { Write-Host "The server window closed." -ForegroundColor Red; exit 1 }
}
Write-Host "Nibbler did not answer within $WaitSec s; see its window and $log." -ForegroundColor Red
exit 1
