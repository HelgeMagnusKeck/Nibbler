# Stops the Nibbler server on a port, which frees its GPU memory, and closes its window.
# A server that is still working on requests is left running unless -Force is given.
# Runs in Windows PowerShell 5.1 and pwsh.
#   stop-nibbler.ps1               the server on port 8085
#   stop-nibbler.ps1 -Force        also when requests are running
#   stop-nibbler.ps1 -Port 8086
# Installed by installer\install.ps1 (bin\nibbler.exe next to this script): the port from settings.json unless -Port.
param(
    [int]$Port = 8085,
    [switch]$Force
)

$settingsFile = Join-Path $PSScriptRoot 'settings.json'
if (-not $PSBoundParameters.ContainsKey('Port') -and (Test-Path (Join-Path $PSScriptRoot 'bin\nibbler.exe')) -and (Test-Path $settingsFile)) {
    try { $s = Get-Content -Raw $settingsFile | ConvertFrom-Json -ErrorAction Stop; if ($s.port) { $Port = [int]$s.port } } catch { }
}

$owner = Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue | Select-Object -First 1
$p = if ($owner) { Get-Process -Id $owner.OwningProcess -ErrorAction SilentlyContinue } else { $null }
if (-not $p -or $p.ProcessName -ne 'nibbler') {
    if ($p) { Write-Host "Port $Port belongs to $($p.ProcessName) (PID $($p.Id)), not to Nibbler." -ForegroundColor Yellow }
    else { Write-Host "Nibbler is not running on port $Port." -ForegroundColor Yellow }
    # a window left from a server that ended by itself
    Get-Process pwsh, powershell, cmd -ErrorAction SilentlyContinue | Where-Object { $_.MainWindowTitle -like "*Nibbler server :$Port*" } |
        Stop-Process -Force -ErrorAction SilentlyContinue
    exit 0
}

# Requests in progress? (the server answers /slots without a key only on its own PC)
if (-not $Force) {
    $busy = @()
    try {
        $slots = Invoke-RestMethod -TimeoutSec 3 "http://127.0.0.1:$Port/slots"
        $busy = @($slots | Where-Object { $_.is_processing })
    } catch { }
    if ($busy.Count) {
        Write-Host "Nibbler is working on $($busy.Count) request(s); it keeps running. Use -Force to stop it anyway." -ForegroundColor Yellow
        foreach ($s in $busy) { Write-Host ("  slot {0}: {1}, {2} tokens written" -f $s.id, $s.state, $s.generated) }
        exit 1
    }
}

Write-Host "Stopping Nibbler on port $Port (PID $($p.Id), $($p.Path)) ..."
Stop-Process -Id $p.Id -Force
[void]$p.WaitForExit(15000)
Get-Process pwsh, powershell, cmd -ErrorAction SilentlyContinue | Where-Object { $_.MainWindowTitle -like "*Nibbler server :$Port*" } |
    Stop-Process -Force -ErrorAction SilentlyContinue
if (Get-Process -Id $p.Id -ErrorAction SilentlyContinue) {
    Write-Host "Nibbler is still running." -ForegroundColor Red
    exit 1
}
Write-Host "Nibbler stopped; its GPU memory is free." -ForegroundColor Green
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    $gpu = & nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>$null | Select-Object -First 1
    if ($gpu) {
        $used, $total = $gpu -split ',\s*'
        Write-Host ("GPU memory in use now: {0:N1} of {1:N0} GB" -f ([double]$used / 1024), ([double]$total / 1024))
    }
}
