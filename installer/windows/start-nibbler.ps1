# start-nibbler.ps1 - starts the server of this folder with settings.json and waits until it is ready. It goes on when
# this window closes; its messages go to logs\server.log. stop-nibbler.ps1 ends it.
#   -Foreground   stay in this window and show the messages here; Ctrl+C stops the server
param([switch]$Foreground)

. (Join-Path $PSScriptRoot 'installer\common.ps1')

Invoke-Main {
    $root = $PSScriptRoot
    $exe, $settings, $logs = 'bin\nibbler.exe', 'settings.json', 'logs' | ForEach-Object { Join-Path $root $_ }
    if (-not (Test-Path -LiteralPath $exe)) { throw "There is no $exe. Install the server first (INSTALL.txt)." }
    if (-not (Test-Path -LiteralPath $settings)) {
        throw 'There is no settings.json yet, because no model is installed. "install.cmd" in this folder adds one.'
    }
    $own = Get-OwnServer $root
    if ($own) { Say "The server is already running (process $($own[0].Id)): http://$(Get-Address $root)"; return }
    [void](New-Item -ItemType Directory -Force $logs)
    $log = Join-Path $logs 'server.log'
    if (Test-Path -LiteralPath $log) { Move-Item -LiteralPath $log (Join-Path $logs 'server.1.log') -Force }
    if ($Foreground) {
        & $exe --settings $settings
        if ($LASTEXITCODE) { throw "The server ended with exit code $LASTEXITCODE." }
        return
    }

    # Through the shell, so that the server inherits no handle: a program that reads this script's output would
    # otherwise wait until the server ends. The paths travel as variables, because cmd would replace a %name% in them.
    $env:NIBBLER_RUN, $env:NIBBLER_RUN_SETTINGS, $env:NIBBLER_RUN_LOG = $exe, $settings, $log
    $cmd = Start-Process "$env:SystemRoot\System32\cmd.exe" -WindowStyle Hidden -PassThru -WorkingDirectory $root -ArgumentList `
        '/d /v:off /s /c ""%NIBBLER_RUN%" --settings "%NIBBLER_RUN_SETTINGS%" >"%NIBBLER_RUN_LOG%" 2>&1"'

    $at = 0
    $seen = ''
    while ($true) {
        $ended = $cmd.HasExited
        if (Test-Path -LiteralPath $log) {
            $new = Read-Shared $log $at
            $at = $new.End
            $seen += $new.Text
            if ($new.Text) { Write-Host $new.Text -NoNewline }
        }
        if ($seen -match ' is ready on ') { break }
        if ($ended) { throw "The server ended while starting. Its messages are in $log" }
        Start-Sleep -Milliseconds 100
    }
    Say "The dashboard: http://$(Get-Address $root)/   To stop the server: stop-nibbler.cmd"
}
