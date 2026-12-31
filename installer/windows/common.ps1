# common.ps1 - what install, uninstall, start and stop share: messages, JSON files, copying and removing files, running
# programs, and finding and stopping the server of this installation. Runs in Windows PowerShell 5.1 and in PowerShell 7. The scripts are plain
# ASCII, because 5.1 reads a file without a byte order mark in the computer's own code page.
$ErrorActionPreference = 'Stop'
$Utf8 = New-Object System.Text.UTF8Encoding $false
$Invariant = [Globalization.CultureInfo]::InvariantCulture

function Say([string]$Text = '') { Write-Host $Text }
function Warn([string]$Text) { Write-Host "Note: $Text" -ForegroundColor Yellow }

# Runs a script's work. A failure is one sentence in red and exit code 1; one that nobody foresaw says where it was too.
function Invoke-Main([scriptblock]$Work) {
    try { & $Work; exit 0 }
    catch {
        Write-Host ''
        Write-Host $_.Exception.Message -ForegroundColor Red
        if ($_.CategoryInfo.Category -ne 'OperationStopped' -or $_.TargetObject -isnot [string]) { Write-Host $_.ScriptStackTrace }
        exit 1
    }
}

# ---- Paths --------------------------------------------------------------------------------------------------------

function Get-Root([string]$Root) {
    if (-not $Root) { $Root = $env:NIBBLER_SERVER_ROOT }
    if (-not $Root) { $Root = Join-Path $env:LOCALAPPDATA 'Nibbler' }
    $full = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Root).TrimEnd('\')
    if ($full.Length -le 2) { throw "$Root is a whole drive: choose a folder on it" }
    $full
}

# A path as it stands in the settings: whole, and with forward slashes, which need no escapes in JSON.
function ConvertTo-SettingsPath([string]$Path) { $Path.Replace('\', '/') }

function Get-Full([string]$Path) { [IO.Path]::GetFullPath($Path).TrimEnd('\', '/') }

function Test-Inside([string]$Path, [string]$Folder) {
    (Get-Full $Path).StartsWith((Get-Full $Folder) + '\', [StringComparison]::OrdinalIgnoreCase)
}

# ---- JSON ---------------------------------------------------------------------------------------------------------

# ConvertFrom-Json's objects as ordered maps, which can be changed. A list stays a list, also with one member.
function ConvertTo-Map($Value) {
    if ($Value -is [Management.Automation.PSCustomObject]) {
        $map = [ordered]@{}
        foreach ($p in $Value.PSObject.Properties) { $map[$p.Name] = ConvertTo-Map $p.Value }
        return $map
    }
    if ($Value -is [array]) {
        $list = New-Object Collections.ArrayList
        foreach ($v in $Value) { [void]$list.Add((ConvertTo-Map $v)) }
        return , $list
    }
    return $Value
}

function Read-Json([string]$Path) {
    try { return ConvertTo-Map (ConvertFrom-Json ([IO.File]::ReadAllText($Path))) }
    catch { throw "$Path cannot be read as JSON: $($_.Exception.Message)" }
}

function ConvertTo-JsonText([string]$Text) {
    $b = New-Object Text.StringBuilder
    foreach ($c in $Text.ToCharArray()) {
        if ($c -eq '"' -or $c -eq '\') { [void]$b.Append('\').Append($c) }
        elseif ([int]$c -lt 32) { [void]$b.Append(('\u{0:x4}' -f [int]$c)) }
        else { [void]$b.Append($c) }
    }
    '"' + $b + '"'
}

# Objects over several lines, lists of plain values in one: ConvertTo-Json of 5.1 writes a form nobody can edit.
function ConvertTo-NiceJson($Value, [string]$Indent = '') {
    if ($null -eq $Value) { return 'null' }
    if ($Value -is [bool]) { if ($Value) { return 'true' } else { return 'false' } }
    if ($Value -is [string]) { return ConvertTo-JsonText $Value }
    if ($Value -is [double] -or $Value -is [single]) { return $Value.ToString('R', $Invariant) }
    if ($Value -is [ValueType]) { return ([IFormattable]$Value).ToString($null, $Invariant) }
    $in = $Indent + '  '
    if ($Value -is [Collections.IDictionary]) {
        if ($Value.Count -eq 0) { return '{}' }
        $lines = foreach ($k in $Value.Keys) { $in + (ConvertTo-JsonText $k) + ': ' + (ConvertTo-NiceJson $Value[$k] $in) }
        return "{`n" + ($lines -join ",`n") + "`n$Indent}"
    }
    $items = @(foreach ($v in $Value) { ConvertTo-NiceJson $v $in })
    if (-not ($Value | Where-Object { $_ -is [Collections.IDictionary] })) { return '[' + ($items -join ', ') + ']' }
    "[`n" + (($items | ForEach-Object { $in + $_ }) -join ",`n") + "`n$Indent]"
}

# Written beside its place first, so that a computer that goes off leaves the old file or the new one.
function Write-Json([string]$Path, $Value) {
    [IO.File]::WriteAllText("$Path.new", (ConvertTo-NiceJson $Value) + "`n", $Utf8)
    Move-Item -LiteralPath "$Path.new" -Destination $Path -Force
}

# ---- Files --------------------------------------------------------------------------------------------------------

# What may become the name of a file or a folder. Names in a model.json and in the list of kernels come from elsewhere.
$Plain = '^(?!\.+$)[A-Za-z0-9._-]+\z'

function Format-Size([long]$Bytes) { if ($Bytes -ge 1e8) { ($Bytes / 1e9).ToString('F1', $Invariant) + ' GB' } else { ($Bytes / 1e6).ToString('F1', $Invariant) + ' MB' } }

function Get-Sha256([string]$Path) {
    # Windows' own implementation: the managed one of PowerShell 5.1 takes three times as long
    $sha = if ($PSVersionTable.PSVersion.Major -lt 6) { New-Object Security.Cryptography.SHA256Cng } else { [Security.Cryptography.SHA256]::Create() }
    $f = New-Object IO.FileStream $Path, 'Open', 'Read', 'Read', 4194304
    try { -join ($sha.ComputeHash($f) | ForEach-Object { $_.ToString('x2') }) } finally { $f.Dispose(); $sha.Dispose() }
}

# Does something with a file, again for some seconds when it fails: a virus scanner may hold a program for a moment
function Invoke-Retrying([scriptblock]$Work, [string]$Problem) {
    for ($i = 0; ; $i++) {
        try { & $Work; return }
        catch { if ($i -ge 20) { throw "${Problem}: $($_.Exception.Message)" }; Start-Sleep -Milliseconds 250 }
    }
}

function Copy-Retrying([string]$From, [string]$To) {
    [void](New-Item -ItemType Directory -Force (Split-Path -Parent $To))
    Invoke-Retrying { Copy-Item -LiteralPath $From -Destination $To -Force } "$To cannot be written"
    Unblock-File -LiteralPath $To   # Windows marks what came out of a downloaded archive and asks at every start
}

function Remove-Retrying([string]$Path) {
    Invoke-Retrying { if (Test-Path -LiteralPath $Path) { Remove-Item -LiteralPath $Path -Recurse -Force } } "$Path cannot be removed"
}

# The model files of some kernels in the installation's own models folder: those their model.json names, whole or begun.
# A link to a folder elsewhere is the user's, and not followed.
function Get-ModelFiles([string]$Root, [string[]]$Kernels) {
    foreach ($k in $Kernels) {
        $file = Join-Path $Root "bin\kernels\$k\model.json"
        if (-not (Test-Path -LiteralPath $file)) { continue }
        try { $parts = (Read-Json $file).parts } catch { Warn $_.Exception.Message; continue }
        foreach ($p in $parts) { foreach ($f in $p.files) { Get-OwnFile $Root "$($p.folder)/$($f.name)" } }
    }
}

function Get-OwnFile([string]$Root, [string]$Name) {
    $at = Join-Path $Root 'models'
    $words = $Name -split '/'
    if ($words | Where-Object { $_ -notmatch $Plain }) { return }
    foreach ($w in $words | Select-Object -SkipLast 1) {
        $at = Join-Path $at $w
        if ((Get-Item -LiteralPath $at -Force -ErrorAction SilentlyContinue).LinkType) { return }
    }
    $at = Join-Path $at $words[-1]
    Get-Item -LiteralPath $at, "$at.part" -Force -ErrorAction SilentlyContinue
}

function Remove-EmptyFolders([string]$Folder) {
    Get-ChildItem -LiteralPath $Folder -Recurse -Directory -ErrorAction SilentlyContinue | Sort-Object { $_.FullName.Length } -Descending |
        Where-Object { -not (Get-ChildItem -LiteralPath $_.FullName -Force) } | ForEach-Object { Remove-Item -LiteralPath $_.FullName -Force }
}

# ---- Programs -----------------------------------------------------------------------------------------------------

# Runs a program without a window and returns what it wrote, as UTF-8.
function Invoke-Quiet([string]$Exe, [string[]]$Arguments) {
    $info = New-Object Diagnostics.ProcessStartInfo
    $info.FileName = $Exe
    $info.Arguments = ($Arguments | ForEach-Object { '"' + ($_ -replace '(\\*)"', '$1$1\"' -replace '(\\+)$', '$1$1') + '"' }) -join ' '
    $info.UseShellExecute = $false
    $info.CreateNoWindow = $true
    $info.RedirectStandardOutput = $info.RedirectStandardError = $true
    $info.StandardOutputEncoding = $info.StandardErrorEncoding = $Utf8
    $p = [Diagnostics.Process]::Start($info)
    $err = $p.StandardError.ReadToEndAsync()
    $out = $p.StandardOutput.ReadToEnd()
    $p.WaitForExit()
    @{ Code = $p.ExitCode; Out = $out; Err = $err.Result }
}

# ---- What a folder holds ------------------------------------------------------------------------------------------

# Whether a package.json is this server's. That of an earlier installation, one server for one model, has the same name
# and no kernel interface.
function Test-Ours($Package) { $Package.name -eq 'nibbler' -and [bool]$Package.interface }

# ---- The running server -------------------------------------------------------------------------------------------

# Only processes of this installation's program: another Nibbler on the computer is none of our business.
function Get-OwnServer([string]$Root) {
    $exe = Join-Path $Root 'bin\nibbler.exe'
    @(Get-Process -Name nibbler -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $exe })
}

# Where the running server listens: its log knows, also when the settings have changed since it started.
function Get-Address([string]$Root) {
    $log = Join-Path $Root 'logs\server.log'
    if (Test-Path -LiteralPath $log) {
        $m = [regex]::Matches((Read-Shared $log 0).Text, 'listening on http://(\S+):(\d+)')
        if ($m.Count) { return ($m[$m.Count - 1].Groups[1].Value -replace '^(0\.0\.0\.0|\[?::\]?)$', '127.0.0.1') + ':' + $m[$m.Count - 1].Groups[2].Value }
    }
    $file = Join-Path $Root 'settings.json'
    $s = if (Test-Path -LiteralPath $file) { Read-Json $file } else { @{} }
    $listen = if ($s.host) { $s.host } else { $s.listen }   # "listen" in an earlier installation
    $at = if ($listen) { [string]$listen -replace '^(0\.0\.0\.0|::)$', '127.0.0.1' } else { '127.0.0.1' }
    $at + ':' + $(if ($s.port) { $s.port } else { 8080 })
}

# A file another process writes to, from a position on.
function Read-Shared([string]$Path, [long]$From) {
    $f = New-Object IO.FileStream $Path, 'Open', 'Read', 'ReadWrite, Delete'
    try {
        [void]$f.Seek($From, 'Begin')
        $text = (New-Object IO.StreamReader $f, $Utf8).ReadToEnd()
        @{ Text = $text; End = $f.Position }
    } finally { $f.Dispose() }
}

# Requests that run or wait. $null: the server does not say.
function Get-Busy([string]$Root) {
    $status = Get-Answer $Root '/v1/status'
    if ($status) { return [int]$status.activity.in_flight }
    $slots = Get-Answer $Root '/slots'   # of an earlier installation
    if ($slots) { return @($slots | Where-Object { $_.is_processing }).Count }
}

# What the running server answers to a question, $null when it does not
function Get-Answer([string]$Root, [string]$Path) {
    try {
        $request = [Net.WebRequest]::Create('http://' + (Get-Address $Root) + $Path)
        $request.Proxy = $null
        $request.Timeout = $request.ReadWriteTimeout = 5000
        $file = Join-Path $Root 'settings.json'
        $key = if (Test-Path -LiteralPath $file) { (Read-Json $file).apiKey }
        if ($key) { $request.Headers.Add('Authorization', "Bearer $key") }
        $answer = $request.GetResponse()
        try { return ConvertFrom-Json (New-Object IO.StreamReader $answer.GetResponseStream()).ReadToEnd() }
        finally { $answer.Dispose() }
    } catch { return $null }
}

# Stops this installation's server the clean way and returns whether there was one. A server at work is left alone
# without -Force. It gets two minutes, because it finishes loading a model and saves conversations before it ends.
function Stop-OwnServer([string]$Root, [switch]$Force) {
    $all = Get-OwnServer $Root
    if (-not $all) { return $false }
    if (-not $Force) {
        $busy = Get-Busy $Root
        if ($busy) { throw "The server is answering $busy request(s). Try again when it is done, or use -Force." }
    }
    foreach ($p in $all) {
        try {
            $stop = [Threading.EventWaitHandle]::OpenExisting("Local\nibbler-stop-$($p.Id)")
            [void]$stop.Set()
            $stop.Dispose()
        } catch {
            if ($p.HasExited) { continue }
            if (-not $Force) { throw "The server (process $($p.Id)) cannot be asked to stop: it runs in another logon session. -Force ends it." }
            $p.Kill()
        }
        if (-not $p.WaitForExit(120000)) {
            if (-not $Force) { throw "The server (process $($p.Id)) has not ended after two minutes. -Force ends it." }
            $p.Kill()
            [void]$p.WaitForExit(10000)
        }
    }
    return $true
}

# ---- Shortcuts ----------------------------------------------------------------------------------------------------

# The folder of the shortcuts in the Start menu, at sign-in (Startup) or on the desktop (Desktop). NIBBLER_START_MENU:
# another place for all three, for the tests.
function Get-ShortcutFolder([string]$Place = 'Programs') {
    $at = if ($env:NIBBLER_START_MENU) { Join-Path $env:NIBBLER_START_MENU $Place } else { [Environment]::GetFolderPath($Place) }
    if ($Place -eq 'Programs') { Join-Path $at 'Nibbler' } else { $at }
}

# The shortcuts in such a folder that lead to this installation, and no others
function Get-Shortcuts([string]$Root, [string]$Place = 'Programs') {
    $shell = New-Object -ComObject WScript.Shell
    foreach ($name in 'Start Nibbler', 'Stop Nibbler', 'Uninstall Nibbler') {
        $path = Join-Path (Get-ShortcutFolder $Place) "$name.lnk"
        if (-not (Test-Path -LiteralPath $path)) { continue }
        $link = $shell.CreateShortcut($path)
        if ($link.WorkingDirectory -eq $Root) { $link }
    }
}

function Remove-Shortcuts([string]$Root, [string[]]$Places = @('Programs', 'Startup', 'Desktop')) {
    foreach ($place in $Places) { Get-Shortcuts $Root $place | ForEach-Object { Remove-Item -LiteralPath $_.FullName -Force } }
    $folder = Get-ShortcutFolder
    if ($Places -notcontains 'Programs' -or -not (Test-Path -LiteralPath $folder)) { return }
    if (-not (Get-ChildItem -LiteralPath $folder -Filter *.lnk)) { Remove-Item -LiteralPath (Join-Path $folder 'Nibbler Dashboard.url') -Force -ErrorAction SilentlyContinue }
    if (-not (Get-ChildItem -LiteralPath $folder -Force)) { Remove-Item -LiteralPath $folder -Force }
}
