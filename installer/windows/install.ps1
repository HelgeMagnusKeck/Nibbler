# install.ps1 - installs the server from the unpacked package it lies in, updates an installation, or changes its models
# and kernels (then also from the installation's own copy of this file). Kernels come from the list of kernels, model files
# from Hugging Face or from where they already are; all are checked against the checksums in the list and in model.json.
#
#   install.ps1                                      asks which models to install, and updates the kernels
#   install.ps1 -Models qwen4,cascade3               these, without a question about them; all: every one this computer
#                                                    can run; none: only the program
#   install.ps1 -ModelDir qwen4=D:\Models\Qwen4      the model's files are there: nothing is downloaded or copied. Several
#                                                    are joined with ; and qwen4/drafter=<path> names one part
#   install.ps1 -With qwen4/w4 -Without nano5/trunk4 parts a model can do without
#   install.ps1 -DefaultModel qwen4 -Port 8085       the model that is loaded at the start; the port (8085)
#   install.ps1 -UpdateKernels                       brings the installed kernels to their newest version for this server
#   install.ps1 -RemoveKernel cascade3               removes kernels and takes their models out of the settings;
#               -RemoveModels                        with it: deletes their downloaded model files too
#   install.ps1 -AddKernel <folder, zip, tar.gz>     a kernel that is not on the list. It is a program: it can do what you can
#   install.ps1 -DryRun                              says what would be done, and changes nothing
#   -Root <folder>         where the server goes (%LOCALAPPDATA%\Nibbler, or NIBBLER_SERVER_ROOT)
#   -NoStart, -NoShortcuts, -Autostart, -NoAutostart
#   -Unattended            no questions: without -Models no model is added
#   -Verify                compute the checksums again, of the files in folders of your own too
#   -NoConvert             leave the settings of the earlier installations, one for each model, alone. The one in the same
#                          folder is replaced all the same; its settings are kept as settings.earlier.json
#   -EarlierIn <folder>    where those are (%LOCALAPPDATA%)
#   -Force                 also when the server is answering requests, or the graphics card is one a model does not run on
# NIBBLER_KERNEL_LIST names another list of kernels, an address or a file.
param(
    [string]$Root, [string[]]$Models, [string[]]$ModelDir, [string[]]$With, [string[]]$Without, [string]$DefaultModel,
    [int]$Port, [string]$AddKernel, [switch]$UpdateKernels, [string[]]$RemoveKernel, [switch]$RemoveModels, [string]$EarlierIn = $env:LOCALAPPDATA,
    [switch]$NoConvert, [switch]$NoStart, [switch]$NoShortcuts, [switch]$Autostart, [switch]$NoAutostart, [switch]$DryRun,
    [switch]$Unattended, [switch]$Verify, [switch]$Force
)

. (Join-Path $PSScriptRoot 'installer\common.ps1')
. (Join-Path $PSScriptRoot 'installer\gpus.ps1')
. (Join-Path $PSScriptRoot 'installer\kernels.ps1')
$Source = $PSScriptRoot
$HubBase = if ($env:NIBBLER_HF_BASE) { $env:NIBBLER_HF_BASE.TrimEnd('/') } else { 'https://huggingface.co' }   # another one: tests

# ---- This computer ------------------------------------------------------------------------------------------------

function Get-Platform {
    # Windows' own architecture: the environment variable says AMD64 in an emulated shell
    $a = (Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\Session Manager\Environment').PROCESSOR_ARCHITECTURE
    if ($a -eq 'ARM64') { 'win-arm64' } else { 'win-x64' }
}

# ---- The models that can be had -----------------------------------------------------------------------------------

function Get-Size($Part) { [long]($Part.files | ForEach-Object { $_.size } | Measure-Object -Sum).Sum }
# Whether a folder has all files of a part, by name and size
function Test-Part([string]$Folder, $Part) {
    foreach ($f in $Part.files) {
        $i = Get-Item -LiteralPath (Join-Path $Folder $f.name) -Force -ErrorAction SilentlyContinue
        if (-not $i -or $i.Length -ne $f.size) { return $false }
    }
    [bool]$Part.files.Count
}

# What to know about a model before it is installed, in sentences: whether it runs is not known, or memory looks too small
function Get-Notes($Model) {
    if ($Model.gpus -and -not $Gpus) { "No NVIDIA or AMD graphics card was found (it needs its driver to be seen), so it is not known whether $($Model.title) runs on this computer." }
    $unsure = Get-UnsureGpu $Model
    if ($unsure.Id -eq 'nvidia:') { "The NVIDIA driver does not answer, so it is not known whether $($Model.title) runs on this computer: install the driver, or update it." }
    elseif ($unsure) { "It is not known whether $($Model.title) runs on $(Get-GpuWords $unsure.Id $unsure.Name)." }
    $gpu = Get-ModelGpu $Model
    $need = if ($gpu -and $Model.memory_on -and $Model.memory_on.Contains($gpu.Id)) { $Model.memory_on[$gpu.Id] } else { $Model.memory }
    if (-not $need) { return }
    if ($gpu.Gib -and $need.gpu_gib -gt $gpu.Gib) {
        "$($Model.title) needs about $($need.gpu_gib) GiB of GPU memory with its usual options, and there are $([math]::Round($gpu.Gib))." +
            $(if ($gpu.Id -like 'nvidia:*') { " With shared memory the NVIDIA app sets the GPU's part (System, Advanced, GPU memory)." })
    } elseif ($need.ram_gib -gt $RamGib) { "$($Model.title) needs about $($need.ram_gib) GiB of memory beside the GPU's, and this computer has $([math]::Round($RamGib))." }
}

# ---- Settings of the earlier installations -------------------------------------------------------------------------

# The earlier installations: each had one server for one model, a folder of its own and a settings.json in another form.
# installer\earlier-settings.json says which there were and how their settings are called here.
# The one this server takes the place of is in its own folder, and later on only its settings are, under another name.
function Get-Earlier {
    $kept = Join-Path $Root $Rules.inPlace.settings
    $here = $InPlace -or $OldForm -or (Test-Path -LiteralPath $kept)
    foreach ($e in $Rules.installations) {
        $at = Join-Path $EarlierIn $e.windows
        $isHere = $here -and $e.kernel -eq $Rules.inPlace.kernel
        if ($isHere) { $at = $Root } elseif ($at -eq $Root) { continue }
        $file = Join-Path $at 'settings.json'
        if ($isHere -and -not (($InPlace -or $OldForm) -and (Test-Path -LiteralPath $file))) { $file = $kept }
        if (-not (Test-Path -LiteralPath $file) -and -not (Test-Path -LiteralPath (Join-Path $at 'bin\nibbler.exe'))) { continue }
        $newest = @(Get-Item -Path (Join-Path $at 'logs\*.log'), $file -ErrorAction SilentlyContinue) | Sort-Object LastWriteTimeUtc | Select-Object -Last 1
        $s = if (Test-Path -LiteralPath $file) { Read-Json $file } else { [ordered]@{} }
        foreach ($k in @($s.Keys)) { if ($null -eq $s[$k] -or ($s[$k] -is [string] -and -not $s[$k])) { $s.Remove($k) } }
        @{ Rule = $e; At = $at; IsHere = $isHere; Settings = $s; LastUsed = $(if ($newest) { $newest.LastWriteTimeUtc } else { [datetime]::MinValue }) }
    }
}

# A value as an option of this kind has it; $null: it does not fit
function ConvertTo-Option($Value, $Option) {
    $text = if ($Value -is [string]) { $Value.Trim() } elseif ($Value -is [ValueType]) { ConvertTo-NiceJson $Value } else { return $null }
    switch ($Option.kind) {
        'flag' { if ($text -in 'true', 'on') { return $true }; if ($text -in 'false', 'off') { return $false } }
        'integer' { $n = 0L; if ([long]::TryParse($text, 'Integer, AllowDecimalPoint', $Invariant, [ref]$n)) { return $n } }
        'real' { $n = 0.0; if ([double]::TryParse($text, 'Float', $Invariant, [ref]$n)) { return $n } }
        'choice' { if ($Option.choices -ccontains $text) { return $text } }
        'path' { if ([IO.Path]::IsPathRooted($text)) { return ConvertTo-SettingsPath $text } }
        default { if ($Value -is [string]) { return $text } }
    }
}

# The options of an earlier installation under the names of the model's kernel, its model's name and folder, and a line
# for everything that is not taken over
function Convert-Earlier($Earlier, $Kernel) {
    $rule, $s = $Earlier.Rule, $Earlier.Settings
    $options = [ordered]@{}
    $lost = New-Object Collections.ArrayList
    $find = { param($Key) $Kernel.options | Where-Object { $_.key -ceq $Key } }
    $isOn = { param($Key) "$($s[$Key])" -in 'true', 'on' }
    foreach ($key in $rule.with.Keys) {
        if (& $isOn $key) { foreach ($k in $rule.with[$key].Keys) { if (& $find $k) { $options[$k] = $rule.with[$key][$k] } } }
    }
    $taken = @($Rules.host.Keys) + $Rules.name + $rule.modelDir
    foreach ($w in $rule.switched) {
        $taken += $w.switch, $w.value
        $value = if ($s[$w.value]) { $s[$w.value] } else { $w.otherwise }
        if ((& $isOn $w.switch) -and $value -and (& $find $w.option)) { $options[$w.option] = ConvertTo-Option $value (& $find $w.option) }
    }
    if ($rule.disk) {
        $taken += $rule.disk.folder, $rule.disk.option
        if ($s[$rule.disk.folder] -and (& $find $rule.disk.option)) {
            $gib = if ($s[$rule.disk.option]) { $s[$rule.disk.option] } else { $rule.disk.gib }
            $options[$rule.disk.option] = ConvertTo-Option $gib (& $find $rule.disk.option)
            [void]$lost.Add("$($rule.disk.folder): conversations are saved in this installation's store folder now, and those saved earlier stay behind")
        }
    }
    foreach ($key in $s.Keys) {
        if ($taken -ccontains $key) { continue }
        $value = $s[$key]
        $number = 0.0
        $isNumber = [double]::TryParse("$value", 'Float', $Invariant, [ref]$number)
        if ($isNumber -and (($number -eq 0 -and $rule.zeroIsUnset -ccontains $key) -or ($number -lt 0 -and $rule.negativeIsUnset -ccontains $key))) { continue }
        # Without a word about its partner a switch that is on had its effect
        $partner = $rule.onlyWith[$key]
        if ($partner -and -not (& $isOn $partner) -and ($null -ne $s[$partner] -or -not (& $isOn $key))) {
            [void]$lost.Add("$key, which had no effect without $partner")
            continue
        }
        if ($rule.values[$key] -and $rule.values[$key].Contains("$value".ToLower())) {
            $value = $rule.values[$key]["$value".ToLower()]
            if ($null -eq $value) { continue }
        }
        $name = if ($rule.options.Contains($key)) { $rule.options[$key] } else { $key }
        $option = & $find $name
        if (-not $option) { if (-not $rule.with.Contains($key)) { [void]$lost.Add("$key, for which there is no option") }; continue }
        $converted = ConvertTo-Option $value $option
        if ($null -eq $converted) { [void]$lost.Add("$key, whose value does not fit the option") } else { $options[$name] = $converted }
    }
    @{ Options = $options; Lost = $lost; Name = $s[$Rules.name]; ModelDir = $s[$rule.modelDir] }
}

# ---- Where a model's parts are ------------------------------------------------------------------------------------

$Given = @{}   # "<kernel>" or "<kernel>/<part>" -> path, from -ModelDir

function Test-Wanted($Model, $Part, $Converted, [bool]$Ask) {
    $id = "$($Model.kernel)/$($Part.name)"
    if ($Part.required -or $Given[$id] -or $With -contains $id) { return $true }
    if ($Without -contains $id) { return $false }
    if ($Converted) { return $Converted.Options.Contains($Part.option) -or [bool]$Part.recommended }
    if (-not $Ask) { return [bool]$Part.recommended }
    Read-Yes "  $($Part.title) ($(Format-Size (Get-Size $Part))) - $($Part.about) Install it?" ([bool]$Part.recommended)
}

# Puts a part into a model's options, or takes it out. The options that go with it (model.json's "with" and "without")
# do not replace what an earlier installation had set.
function Set-Part($Options, $Part, [string]$Path, $Converted) {
    if ($Path) { $Options[$Part.option] = ConvertTo-SettingsPath $Path } else { $Options.Remove($Part.option) }
    $sets, $drops = if ($Path) { $Part.with, $Part.without } else { $Part.without, $Part.with }
    foreach ($k in $drops.Keys) { if (-not $Converted -or -not $Converted.Options.Contains($k)) { $Options.Remove($k) } }
    foreach ($k in $sets.Keys) { if (-not $Converted -or -not $Converted.Options.Contains($k)) { $Options[$k] = $sets[$k] } }
}

# Finds every part of a model: named with -ModelDir, here from an earlier run, in the earlier installation, beside the
# model's folder, else to be downloaded. Returns the settings' entry for the model and the parts to download.
function Resolve-Model($Model, $Earlier, $Converted, [bool]$Ask) {
    $options = [ordered]@{}
    foreach ($k in $Model.options.Keys) { $options[$k] = $Model.options[$k] }
    if ($Converted) { foreach ($k in $Converted.Options.Keys) { $options[$k] = $Converted.Options[$k] } }
    $r = @{ Kernel = $Model.kernel; Dir = ''; Options = $options; Fetch = @(); Used = @() }
    if (-not $Model.parts) { $r.Dir = $Given[$Model.kernel] }
    foreach ($p in $Model.parts) {
        $isModel = -not $p.option
        $id = "$($Model.kernel)/$($p.name)"
        if (-not (Test-Wanted $Model $p $Converted $Ask)) {
            Set-Part $options $p '' $Converted
            continue
        }
        $here = Join-Path $Root "models\$($p.folder)"
        $named = if ($isModel -and $Given[$Model.kernel]) { $Given[$Model.kernel] } else { $Given[$id] }
        if ($named) {
            if ($p.file -and (Test-Path -LiteralPath $named -PathType Container)) { $named = Join-Path $named $p.file }
            if (-not (Test-Path -LiteralPath $named)) { throw "-ModelDir: there is no $named" }
            $path = $named
        } else {
            $before = if ($isModel) { $Converted.ModelDir } elseif ($Converted) { $Converted.Options[$p.option] }
            if ($before -and -not (Test-Path -LiteralPath $before)) { Warn "$before is not there, though the earlier settings name it."; $before = $null }
            $folder = @($here
                if ($Earlier) { Join-Path $Earlier.At "models\$($p.folder)" }
                if ($r.Dir -and -not $isModel) { Join-Path (Split-Path -Parent $r.Dir) $p.folder }) | Where-Object { Test-Part $_ $p } | Select-Object -First 1
            if ($before) { $path = $before }
            elseif ($folder) { $path = if ($p.file) { Join-Path $folder $p.file } else { $folder } }
            elseif ($Converted -and -not $p.required -and $With -notcontains $id) {
                Set-Part $options $p '' $Converted
                continue
            } else { $path = if ($p.file) { Join-Path $here $p.file } else { $here } }
        }
        $path = Get-Full $path
        if ($path -eq (Get-Full $here) -or (Test-Inside $path $here)) { $r.Fetch += @{ Part = $p; Model = $Model } }
        else { $r.Used += @{ Part = $p; At = $(if ($p.file) { Split-Path -Parent $path } else { $path }) } }
        if ($isModel) { $r.Dir = $path } else { Set-Part $options $p $path $Converted }
    }
    $r
}

# The parts of a model in the settings whose files are this installation's own: an update completes and corrects them
function Get-OwnParts($Model, $Entry) {
    foreach ($p in $Model.parts) {
        $here = Join-Path $Root "models\$($p.folder)"
        $path = if (-not $p.option) { $Entry.dir } elseif ($Entry.options -and $Entry.options[$p.option]) { $Entry.options[$p.option] }
                elseif ($p.required -and $Entry.dir -and (Test-Inside $Entry.dir (Join-Path $Root 'models'))) { $here }
        if ($path -and ((Get-Full $path) -eq $here -or (Test-Inside $path $here))) { @{ Part = $p; Model = $Model } }
    }
}

# ---- Downloads ----------------------------------------------------------------------------------------------------

$Checked = $null   # models\.verified.json: files whose checksum was right, with the size and time they had then

function Test-Checked([string]$Id, [string]$Path, $File) {
    if ($null -eq $script:Checked) {
        $cache = Join-Path $Root 'models\.verified.json'
        $script:Checked = [ordered]@{}
        if (Test-Path -LiteralPath $cache) { try { $script:Checked = Read-Json $cache } catch { $script:Checked = [ordered]@{} } }
    }
    $i = Get-Item -LiteralPath $Path -Force -ErrorAction SilentlyContinue
    if (-not $i) { return 'missing' }
    if ($i.Length -ne $File.size) { return 'wrong' }
    $c = $script:Checked[$Id]
    if (-not $c -or "$($c.size)" -ne "$($i.Length)" -or "$($c.mtime)" -ne "$($i.LastWriteTimeUtc.Ticks)" -or ($Verify -and -not $script:Fresh[$Id])) { return 'unknown' }
    if (@($File.sha256) + @($File.sha256_also) -ccontains $c.sha256) { 'right' } else { 'wrong' }
}

$Fresh = @{}   # checked in this run
function Set-Checked([string]$Id, [string]$Path, [string]$Sha) {
    $i = Get-Item -LiteralPath $Path -Force
    $script:Checked[$Id] = [ordered]@{ size = "$($i.Length)"; mtime = "$($i.LastWriteTimeUtc.Ticks)"; sha256 = $Sha }
    $script:Fresh[$Id] = $true
    Write-Json (Join-Path $Root 'models\.verified.json') $script:Checked
}

# One file: goes on where an earlier try stopped, and stands under its own name only when its checksum is right
function Get-ModelFile($Part, $File) {
    $id = "$($Part.folder)/$($File.name)"
    $path = Join-Path $Root "models\$($Part.folder)\$($File.name)"
    $right = @($File.sha256) + @($File.sha256_also)
    $state = Test-Checked $id $path $File
    if ($state -eq 'right') { return }
    if ($state -eq 'unknown') {
        Say "  checking $id"
        $sha = Get-Sha256 $path
        if ($right -ccontains $sha) { Set-Checked $id $path $sha; return }
        Warn "$id is damaged or another version, and is downloaded again."
    }
    [void](New-Item -ItemType Directory -Force (Split-Path -Parent $path))
    $partial = "$path.part"
    $url = "$HubBase/$($File.repo)/resolve/$($File.commit)/$($File.path)"
    $quiet = if ([Console]::IsErrorRedirected) { '-sS' } else { '--progress-bar' }
    for ($try = 1; ; $try++) {
        $have = if (Test-Path -LiteralPath $partial) { (Get-Item -LiteralPath $partial -Force).Length } else { 0 }
        if ($have -gt $File.size) { Remove-Item -LiteralPath $partial -Force; $have = 0 }
        if ($have -lt $File.size) {
            Say "  downloading $id ($(Format-Size $File.size)$(if ($have) { ', going on at ' + (Format-Size $have) }))"
            & "$env:SystemRoot\System32\curl.exe" $quiet -fL --retry 5 --retry-delay 5 --connect-timeout 30 --speed-limit 1024 --speed-time 120 -C - -o $partial $url
            $code = $LASTEXITCODE
            if ($code -in 22, 33 -and $have) { Remove-Item -LiteralPath $partial -Force; if ($try -lt 3) { continue } }   # the server cannot go on in the middle
            if ($code) { throw "$url could not be downloaded (curl's exit code $code). Run the installer again: it goes on where it stopped." }
        }
        $sha = Get-Sha256 $partial
        if ($right -ccontains $sha) { break }
        Remove-Item -LiteralPath $partial -Force
        if ($try -ge 2) { throw "$id arrived damaged twice: its checksum is not the one in model.json. Nothing was installed under its name." }
        Warn "$id arrived damaged, and is downloaded again from the start."
    }
    Move-Item -LiteralPath $partial -Destination $path -Force
    Set-Checked $id $path $sha
}

# ---- The program --------------------------------------------------------------------------------------------------

function Test-Package {
    $sums = Join-Path $Source 'SHA256SUMS'
    if (-not (Test-Path -LiteralPath $sums)) { throw "$Source is not a complete package: SHA256SUMS is missing. Unpack the whole archive and run install.cmd there." }
    foreach ($line in [IO.File]::ReadAllLines($sums)) {
        if ($line -notmatch '^([0-9a-f]{64})  (.+)$') { continue }
        $name = $Matches[2]
        $path = Join-Path $Source $name
        if (-not (Test-Path -LiteralPath $path) -or (Get-Sha256 $path) -cne $Matches[1]) { throw "The package is damaged: $name is missing or changed. Download and unpack it again." }
        $name
    }
}

# Whether settings.json is still the earlier installation's. It can be so beside this server's program too: when the package
# was unpacked over the earlier one, or when that one was not recognised.
function Test-OldForm {
    $file = Join-Path $Root 'settings.json'
    if (-not (Test-Path -LiteralPath $file)) { return $false }
    $s = Read-Json $file
    -not $s.models -and [bool]($Rules.inPlace.signs | Where-Object { $s.Contains($_) })
}

# Whether the folder holds an earlier installation, which this server takes the place of. A very old one had no
# package.json, and some people deleted it; models.json was never this server's.
function Test-InPlace {
    $package = Join-Path $Root 'package.json'
    if (Test-Path -LiteralPath $package) { $p = Read-Json $package; return $p.name -eq $Rules.inPlace.package -and -not (Test-Ours $p) }
    ($OldForm -or (Test-Path -LiteralPath (Join-Path $Root 'models.json'))) -and (Test-Path -LiteralPath (Join-Path $Root 'bin\nibbler.exe'))
}

# Gives the earlier installation's settings.json another name.
function Save-Earlier {
    $file = Join-Path $Root 'settings.json'
    if (Test-Path -LiteralPath $file) { Move-Item -LiteralPath $file (Join-Path $Root $Rules.inPlace.settings) -Force }
}

# Makes room for this server in an earlier installation: its settings get another name, and what has no successor goes.
# The model files stay. Its shortcuts have the names of ours; those at sign-in and on the desktop are made again.
function Clear-Earlier {
    if (Get-Shortcuts $Root 'Startup') { $script:Autostart = -not $NoAutostart }
    $script:OnDesktop = [bool]@(Get-Shortcuts $Root 'Desktop')
    Save-Earlier
    foreach ($name in $Rules.inPlace.windows) { Remove-Retrying (Join-Path $Root $name) }
    Get-ChildItem -LiteralPath (Join-Path $Root 'bin') -File -ErrorAction SilentlyContinue | ForEach-Object { Remove-Retrying $_.FullName }
    Remove-Shortcuts $Root
}

# The Start menu's shortcuts and, with -Autostart, the one at sign-in. Windows makes none to a path with characters its
# code page does not have.
function Add-Shortcuts([int]$Port) {
    $shell = New-Object -ComObject WScript.Shell
    $start = @{ Name = 'Start Nibbler'; Script = 'start-nibbler'; About = 'Starts the server' }
    $stop = @{ Name = 'Stop Nibbler'; Script = 'stop-nibbler'; About = 'Stops the server' }
    $links = @(@{ In = Get-ShortcutFolder } + $start; @{ In = Get-ShortcutFolder } + $stop
        @{ In = Get-ShortcutFolder; Name = 'Uninstall Nibbler'; Script = 'uninstall'; About = 'Removes the server' }
        if ($OnDesktop) { @{ In = Get-ShortcutFolder 'Desktop' } + $start; @{ In = Get-ShortcutFolder 'Desktop' } + $stop }
        if ($Autostart) { @{ In = Get-ShortcutFolder 'Startup'; Name = 'Start Nibbler'; Script = 'start-nibbler'; About = 'Starts the server at sign-in'; Hidden = $true } })
    foreach ($l in $links) {
        [void](New-Item -ItemType Directory -Force $l.In)
        $link = $shell.CreateShortcut((Join-Path $l.In "$($l.Name).lnk"))
        $link.TargetPath = if ($l.Hidden) { "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe" } else { Join-Path $Root "$($l.Script).cmd" }
        if ($l.Hidden) { $link.Arguments = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$(Join-Path $Root "$($l.Script).ps1")`""; $link.WindowStyle = 7 }
        $link.WorkingDirectory = $Root
        $link.Description = $l.About
        $link.Save()
    }
    [IO.File]::WriteAllText((Join-Path (Get-ShortcutFolder) 'Nibbler Dashboard.url'), "[InternetShortcut]`r`nURL=http://127.0.0.1:$Port/`r`n", $Utf8)
}

# ---- Questions ----------------------------------------------------------------------------------------------------

function Read-Answer([string]$Question) { Write-Host "$Question " -NoNewline; "$([Console]::In.ReadLine())".Trim() }
function Read-Yes([string]$Question, [bool]$Default) {
    $a = Read-Answer "$Question $(if ($Default) { '[Y/n]' } else { '[y/N]' })"
    if ($a) { $a -match '^y' } else { $Default }
}

# Shows the models this computer can run and returns the chosen kernels' names
function Read-Choice($Kernels, $Settings) {
    Say ''
    Say 'The models this server can run here:'
    $not = New-Object Collections.ArrayList
    $n = 0
    $choice = @(foreach ($k in $Kernels.Values) {
        $m = $k.Model
        $why = if ($m) { Get-Obstacle $m } else { $k.Why }
        if ($why) { [void]$not.Add("  Not for this computer: $(if ($m) { $m.title } elseif ($k.Offer) { $k.Offer.Title } else { $k.Name }) ($why)"); continue }
        if (-not $m.parts) { continue }
        $n++
        $size = ($m.parts | Where-Object { $_.required } | ForEach-Object { Get-Size $_ } | Measure-Object -Sum).Sum
        Say ''
        Say "  $n  $($m.title), $(Format-Size $size)$(if (Get-Entry $Settings $k.Name) { '  (installed)' })"
        Say "     $($m.about)"
        Say "     License: $($m.license.name), $($m.license.url)"
        Get-Notes $m | ForEach-Object { Say "     $_" }
        $k.Name
    })
    Say ''
    if ($not.Count) { $not | ForEach-Object { Say $_ }; Say '' }
    if (-not $choice) { Say 'There is none.'; return }
    while ($true) {
        $a = Read-Answer 'Which ones? Numbers with commas between them, or 0 for none now:'
        $numbers = @($a -split '[,\s]+' | Where-Object { $_ })
        if ($numbers -and -not ($numbers | Where-Object { $_ -notmatch '^\d{1,3}$' -or [int]$_ -gt $choice.Count })) { break }
        if ([Console]::In.Peek() -lt 0 -and [Console]::IsInputRedirected) { throw 'There was no answer.' }
    }
    @($numbers | Where-Object { [int]$_ } | ForEach-Object { $choice[[int]$_ - 1] })
}

# ---- The installation ---------------------------------------------------------------------------------------------

function Split-List([string[]]$List, [string]$By) { @($List | ForEach-Object { $_ -split $By } | ForEach-Object { $_.Trim() } | Where-Object { $_ }) }

# The entry of a kernel's model in the settings
function Get-Entry($Settings, [string]$Kernel) {
    $Settings.models | Where-Object { $_.kernel -eq $Kernel -or (-not $_.kernel -and $_.name -eq $Kernel) } | Select-Object -First 1
}

# Lets the installed server read the settings and says what it could not load
function Test-Settings([string]$File) {
    $r = Invoke-Quiet (Join-Path $Root 'bin\nibbler.exe') @('--settings', $File, '--plan')
    if ($r.Out.StartsWith('[')) { ConvertTo-Map (ConvertFrom-Json $r.Out) | ForEach-Object { $_ } | Where-Object { $_.error } | ForEach-Object { Warn "The model $($_.model) cannot be loaded now: $($_.error)" } }
    elseif ($r.Code) { Warn $r.Err.Trim() }
}

function Start-Installed {
    & (Get-Process -Id $PID).Path -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root 'start-nibbler.ps1')
    if ($LASTEXITCODE) { throw 'The server is installed, but did not start.' }
}

$Temp = Join-Path ([IO.Path]::GetTempPath()) ('nibbler-install-' + [guid]::NewGuid().ToString('N').Substring(0, 12))

Invoke-Main { try {
    $script:Root = Get-Root $Root
    $same = $Root -eq $Source.TrimEnd('\')
    $script:Models, $script:With, $script:Without = (Split-List $Models ','), (Split-List $With ','), (Split-List $Without ',')
    foreach ($d in Split-List $ModelDir ';') {
        $name, $path = $d -split '=', 2
        if (-not $path) { throw "-ModelDir ${d}: write it as <kernel>=<folder>" }
        $Given[$name.Trim()] = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($path.Trim())
    }
    $remove = Split-List $RemoveKernel ','
    if ($remove -and ($Models -or $Given.Count -or $With -or $Without -or $DefaultModel -or $Port -or $AddKernel -or $UpdateKernels)) { throw '-RemoveKernel cannot be used together with an option that adds or changes something.' }
    if ($RemoveModels -and -not $remove) { throw '-RemoveModels belongs to -RemoveKernel. All of the server is removed by uninstall.cmd.' }
    $ask = -not $Unattended -and -not $DryRun -and (-not [Console]::IsInputRedirected -or $env:NIBBLER_ASK)   # NIBBLER_ASK: tests
    if (-not (Test-Path -LiteralPath (Join-Path $Source 'package.json'))) { throw "$Source is not a package of the server: package.json is missing." }
    $package = Read-Json (Join-Path $Source 'package.json')
    $Platform = Get-Platform
    if ($package.platform -ne $Platform) { throw "This package is for $($package.platform), and this computer is $Platform. Download the package with that name." }
    $Interface = $package.interface
    $program = if ($same -or $remove) { @() } else { @(Test-Package) }
    $Rules = Read-Json (Join-Path $Source 'installer\earlier-settings.json')

    # The place
    $before = $null
    $its = Join-Path $Root 'package.json'
    $OldForm = Test-OldForm
    $InPlace = Test-InPlace
    if (Test-Path -LiteralPath $its) {
        $before = Read-Json $its
        if (-not $InPlace -and -not (Test-Ours $before)) { throw "$Root holds another program ($($before.name)). Choose another folder with -Root." }
    } elseif ((Get-ChildItem -LiteralPath $Root -Force -ErrorAction SilentlyContinue) -and -not (Test-Path -LiteralPath (Join-Path $Root 'bin\nibbler.exe'))) {
        throw "$Root is not empty and holds no installation of this server. Choose another folder with -Root."
    }
    if ($remove -and ($InPlace -or -not $before)) { throw "$Root holds no installation of this server." }
    $verb = if ($remove) { "Changing the installation of Nibbler $($before.version)" } elseif ($same) { "Changing the installation of Nibbler $($package.version)" } elseif ($before) { "Updating Nibbler $($before.version) to $($package.version)" } else { "Installing Nibbler $($package.version)" }
    Say "$verb in $Root"
    if ($remove) { Remove-Kernels @($remove | Select-Object -Unique) $before $ask; return }

    # This computer
    $Gpus = @(Get-Gpus)
    $RamGib = 0
    try { $RamGib = (Get-CimInstance Win32_OperatingSystem -Property TotalVisibleMemorySize).TotalVisibleMemorySize / 1MB } catch { $RamGib = 1e9 }

    # The settings as they are, or those of the earlier installations
    $file = Join-Path $Root 'settings.json'
    $settings = if (-not $InPlace -and -not $OldForm -and (Test-Path -LiteralPath $file)) { Read-Json $file }
    $old = ConvertTo-NiceJson $settings
    $isNew = $null -eq $settings
    if ($isNew) { $settings = [ordered]@{ port = 8085; store = ConvertTo-SettingsPath (Join-Path $Root 'store'); defaultModel = ''; models = New-Object Collections.ArrayList } }
    elseif (-not $settings.Contains('models')) { $settings['models'] = New-Object Collections.ArrayList }
    $hadModels = [bool]$settings.models.Count
    $earlier = @(if (-not $NoConvert -and $Models -notcontains 'none') { Get-Earlier | Where-Object { -not (Get-Entry $settings $_.Rule.kernel) } })
    # The question about models is for a run that asks for nothing else. An update leaves the models alone, and so do
    # earlier installations whose settings are taken over
    $other = $With -or $Without -or $DefaultModel -or $Port -or $Autostart -or $NoAutostart -or $Verify
    $menu = $ask -and -not $Models -and -not $Given.Count -and -not $AddKernel -and -not $UpdateKernels -and
        (-not $settings.models.Count -or ($same -and -not $other)) -and -not ($isNew -and $earlier)

    # The kernels: the package's own and those of the installation, each in its newer version
    $Exe = Join-Path $Source 'bin\nibbler.exe'
    [void](New-Item -ItemType Directory $Temp)
    $plan = New-Object Collections.ArrayList
    $install = [ordered]@{}   # the kernels that will be copied into the installation
    $kernels = Read-Installed (Join-Path $Source 'bin\kernels')
    $kept = @()
    $theirs = Join-Path $Root 'bin\kernels'
    $update = $UpdateKernels -or $menu
    if (-not $same -and (Test-Path -LiteralPath $theirs)) {
        $update = $true
        foreach ($k in (Read-Installed $theirs).Values) {
            $own = $kernels[$k.Name]
            if ($own) {
                if (-not $k.Described -or (ConvertTo-Version $k.Version) -le (ConvertTo-Version $own.Version)) { continue }
                $kept += $k.Name
            }
            $kernels[$k.Name] = $k
        }
    }
    $use = { param($Kernel, [string]$Line) $kernels[$Kernel.Name] = $install[$Kernel.Name] = $Kernel; [void]$plan.Add($Line) }
    $useListed = { param($Kernel) & $use $Kernel "Install the kernel $($Kernel.Name) $($Kernel.Version) ($(Format-Size $Kernel.Size))" }
    if ($update) {
        $missed = @(Update-Kernels $kernels { param($Kernel, $Old) & $use $Kernel "Update the kernel $($Old.Name) $($Old.Version) to $($Kernel.Version) ($(Format-Size $Kernel.Size))" })
        if ($UpdateKernels -and -not $install.Count -and -not $missed) { Say 'The kernels are up to date.' }
    }

    # The kernel to add now. The same file as on the list is one of the list, wherever it was downloaded. For any other the
    # question comes before the server loads it, which runs its code
    $added = $null
    if ($AddKernel) {
        $from = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($AddKernel)
        if (-not (Test-Path -LiteralPath $from)) { throw "-AddKernel: there is no $from" }
        $sum = if (Test-Path -LiteralPath $from -PathType Leaf) { Get-Sha256 $from }
        $listed = [bool]((Get-List).Values | Where-Object { $sum -and $_.Sums -ccontains $sum })
        if (-not $listed) {
            Warn "The kernel in $from is not on the list of kernels: nobody of this project has looked at it. It is a program that can do whatever you can."
            if ($ask -and -not (Read-Yes 'Add it?' $false)) { throw 'Nothing was changed.' }
        }
        $added = Read-Kernel $from
        if (-not $listed) {
            $owner = if ((Get-List)[$added.Name]) { 'one on the list of kernels' } elseif ($package.kernels | Where-Object { $_.name -eq $added.Name }) { "the server's own" }
            if ($owner) { throw "The kernel in $from calls itself $($added.Name), and so does $owner, but it is another file. A kernel from elsewhere needs a name of its own." }
        }
        & $use $added "Add the kernel $($added.Name) $($added.Version) from $from$(if ($listed) { ', which is on the list of kernels' })"
    }

    # What the list has beside them, when it matters
    $asked = @($Models | Where-Object { $_ -notin 'all', 'none' }) + @($Given.Keys | ForEach-Object { ($_ -split '/')[0] })
    $words = @($Models | Where-Object { $_ -notin 'all', 'none' }) + @($Given.Keys) + $With + $Without
    if ($menu -or $Models -contains 'all' -or ($words | Where-Object { -not $kernels[($_ -split '/')[0]].Described })) { Add-Offers $kernels }
    foreach ($w in $words) {
        $name, $part = $w -split '/', 2
        $k = $kernels[$name]
        if (-not $k) { throw "There is no kernel $name. There are: $($kernels.Keys -join ', ')." }
        if (-not $k.Model) { throw "The model of $name cannot be used on this computer: $($k.Why)." }
        if ($part -and -not ($k.Model.parts | Where-Object { $_.name -eq $part })) { throw "The model of $name has no part $part here. It has: $(($k.Model.parts | ForEach-Object { $_.name }) -join ', ')." }
    }

    # Which models
    $wanted = $asked
    if ($Models -contains 'all') { $wanted += @($kernels.Values | Where-Object { $_.Model.parts -and -not (Get-Obstacle $_.Model) } | ForEach-Object { $_.Name }) }
    if ($added -and $ask -and $added.Model.parts) { $wanted += $added.Name }
    if ($menu) { $wanted = @(Read-Choice $kernels $settings) }
    $wanted = @($wanted | Select-Object -Unique)
    foreach ($n in $wanted) {
        $k = $kernels[$n]
        if ($k.Described) { continue }
        $why = Get-Obstacle $k.Model
        if ($why) { throw "$($k.Model.title) does not run on this computer: $why. (-Force installs it all the same.)" }
        & $useListed (Get-ListedKernel $k.Offer)
    }

    # Earlier installations are taken over by a new one, and when their model is asked for
    $left = @($earlier)
    $earlier = @(foreach ($e in $earlier) {
        $n = $e.Rule.kernel
        if ($wanted -notcontains $n -and ($Models -or -not $isNew) -and -not (($InPlace -or $OldForm) -and $e.IsHere)) { continue }
        if (-not $kernels[$n].Described) {
            Add-Offers $kernels
            $k = $kernels[$n]
            $why = if (-not $k) { 'there is no kernel for its model' } elseif ($k.Model) { Get-Obstacle $k.Model } else { $k.Why }
            if ($why) { Warn "The settings of $($e.Rule.title) are not taken over: $why."; continue }
            try { $kernels[$n] = Get-ListedKernel $k.Offer }
            catch { Warn "$($_.Exception.Message) The settings of $($e.Rule.title) are not taken over now. Later this does it: install.cmd -Models $n"; continue }
        }
        $e
    })
    foreach ($k in $kernels.Values) {
        if ($k.Described -or -not $k.Folder) { continue }
        $how = if ($script:List -and -not $script:List[$k.Name]) { 'you add a version that does (-AddKernel)' } else { 'the kernel is updated: "install.cmd -UpdateKernels" does that when there is a version for this server' }
        Warn "The kernel $($k.Name) $($k.Version) does not fit this server ($($k.Unfit)). Its model cannot be used until $how."
    }

    $fetch, $new = @(), @()
    $used = @()
    $names = @{}   # kernel -> name of its model in the settings
    foreach ($k in @($kernels.Values | Where-Object { $_.Described })) {
        $m = $k.Model
        $entry = Get-Entry $settings $m.kernel
        if ($entry) {
            $names[$m.kernel] = $entry.name
            foreach ($g in @($Given.Keys | Where-Object { ($_ -split '/')[0] -eq $m.kernel })) {
                $part = ($g -split '/', 2)[1]
                $p = $m.parts | Where-Object { $part -and $_.name -eq $part }
                $path = $Given[$g]
                if ($p -and $p.file -and (Test-Path -LiteralPath $path -PathType Container)) { $path = Join-Path $path $p.file }
                if (-not (Test-Path -LiteralPath $path)) { throw "-ModelDir: there is no $path" }
                if ($p -and $p.option) { if (-not $entry.options) { $entry['options'] = [ordered]@{} }; Set-Part $entry.options $p $path }
                else { $entry['dir'] = ConvertTo-SettingsPath $path }
                [void]$plan.Add("Use $path for $($m.title)")
            }
            foreach ($p in $m.parts) {
                if ($With -notcontains "$($m.kernel)/$($p.name)" -or -not $p.option) { continue }
                if (-not $entry.options) { $entry['options'] = [ordered]@{} }
                if ($entry.options[$p.option]) { continue }
                Set-Part $entry.options $p (Join-Path $Root ("models\$($p.folder)\$($p.file)".TrimEnd('\')))
            }
            $fetch += @(Get-OwnParts $m $entry)
            continue
        }
        $e = $earlier | Where-Object { $_.Rule.kernel -eq $m.kernel }
        if (-not $e -and $wanted -notcontains $m.kernel) { continue }
        $why = Get-Obstacle $m
        if ($why -and $e -and $wanted -notcontains $m.kernel) { Warn "The settings of $($e.Rule.title) are not taken over: $why."; continue }
        if ($why -and -not $Force) { throw "$($m.title) does not run on this computer: $why. (-Force installs it all the same.)" }
        Get-Notes $m | ForEach-Object { Warn $_ }
        $converted = $null
        if ($e) { $converted = Convert-Earlier $e $k.Described }
        if (-not $m.parts -and -not $Given[$m.kernel]) { throw "The kernel $($m.kernel) says nothing about where its model can be had: name its folder with -ModelDir $($m.kernel)=<folder>." }
        if ($ask -and -not $e -and $m.parts -and -not $Given[$m.kernel]) {
            Say ''
            $a = Read-Answer "$($m.title): the folder of its files if you have them already (Enter: download them):"
            if ($a) { $Given[$m.kernel] = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($a.Trim('"')) }
        }
        $r = Resolve-Model $m $e $converted ($ask -and -not $e)
        if ($e -and $wanted -notcontains $m.kernel -and ($r.Fetch | Where-Object { -not $_.Part.option -and -not (Test-Part (Join-Path $Root "models\$($_.Part.folder)") $_.Part) })) {
            # Tens of gigabytes are not downloaded because of an old settings file
            Warn "$($e.Rule.title): its settings do not say where the model's files are. To take it over, run the installer with -ModelDir $($m.kernel)=<folder>, or with -Models $($m.kernel) to download them."
            continue
        }
        $name = if ($converted.Name) { $converted.Name } else { $m.kernel }
        for ($i = 2; $settings.models | Where-Object { $_.name -eq $name }; $i++) { $name = "$($m.kernel)-$i" }
        $names[$m.kernel] = $name
        $entry = [ordered]@{ name = $name; dir = ConvertTo-SettingsPath $r.Dir; kernel = $m.kernel }
        if ($r.Options.Count) { $entry['options'] = $r.Options }
        [void]$settings.models.Add($entry)
        $new += $r.Fetch
        $used += $r.Used
        if ($k.Offer -and -not $install[$k.Name]) { & $useListed $k }
        if ($e) {
            [void]$plan.Add("Take over the settings of $($e.Rule.title) in $($e.At)")
            foreach ($l in $converted.Lost) { [void]$plan.Add("  not taken over: $l") }
            $e.Taken = $true
        }
        [void]$plan.Add("Add the model $name ($($m.title)), its files in $($r.Dir)")
        $r.Used | Where-Object { $_.Part.option } | ForEach-Object { [void]$plan.Add("  $($_.Part.title): $($_.At), used where it is") }
    }

    # A server that works is not replaced by one without its model
    if (($InPlace -or $OldForm) -and ($left | Where-Object { $_.IsHere -and -not $_.Taken })) {
        throw "The installation in $Root is left as it is, because its settings cannot be taken over: the note above says why. -NoConvert installs this server without them."
    }

    # The server's own settings: of the earlier installation that ran last
    $taken = @($earlier | Where-Object { $_.Taken } | Sort-Object { $_.LastUsed } -Descending)
    if ($isNew -and $taken) {
        foreach ($k in $Rules.host.Keys) {
            $v = $taken[0].Settings[$k]
            if ($k -eq 'port' -and $null -ne $v) { $v = [int]$v }
            if ($null -ne $v) { $settings[$Rules.host[$k]] = $v }
            foreach ($t in $taken | Select-Object -Skip 1) {
                $other = $t.Settings[$k]
                if ($null -ne $other -and (ConvertTo-NiceJson $other) -ne (ConvertTo-NiceJson $settings[$Rules.host[$k]])) {
                    [void]$plan.Add("  not taken over from $($t.Rule.title): $k$(if ($k -ne 'apiKey') { ' ' + (ConvertTo-NiceJson $other) }) (one server has one)")
                }
            }
        }
        if (-not $DefaultModel) { $settings.defaultModel = $names[$taken[0].Rule.kernel] }
    }
    if ($Port) { $settings['port'] = $Port }
    if ($DefaultModel) {
        $name = if ($names[$DefaultModel]) { $names[$DefaultModel] } else { $DefaultModel }
        if (-not ($settings.models | Where-Object { $_.name -eq $name })) { throw "-DefaultModel: no model of the settings is called $DefaultModel." }
        $settings['defaultModel'] = $name
    } elseif (-not $hadModels -and -not $settings.defaultModel -and $settings.models.Count) { $settings.defaultModel = $settings.models[0].name }
    $changed = ($settings.models.Count -or $Port) -and (ConvertTo-NiceJson $settings) -ne $old

    $fetch = $new + $fetch

    # What is to be downloaded, and whether there is room for it
    $bytes = 0L
    foreach ($f in $fetch) {
        $need = 0L
        foreach ($x in $f.Part.files) {
            $path = Join-Path $Root "models\$($f.Part.folder)\$($x.name)"
            if ((Test-Checked "$($f.Part.folder)/$($x.name)" $path $x) -notin 'missing', 'wrong') { continue }
            $partial = Get-Item -LiteralPath "$path.part" -Force -ErrorAction SilentlyContinue
            $need += $x.size - $(if ($partial) { [math]::Min($partial.Length, $x.size) } else { 0 })
        }
        if ($need) {
            $license = if ($f.Part.license) { $f.Part.license } else { $f.Model.license }
            [void]$plan.Add("Download $($f.Model.title), $($f.Part.title.ToLower()): $(Format-Size $need) from $($f.Part.files[0].repo) (license: $($license.name), $($license.url))")
        }
        $bytes += $need
    }
    if ($bytes) {
        try { $free = (New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($Root))).AvailableFreeSpace } catch { $free = [long]::MaxValue }
        if ($bytes + 1e9 -gt $free) { throw "The download takes $(Format-Size $bytes), and $([IO.Path]::GetPathRoot($Root)) has $(Format-Size $free) free. Choose another place with -Root, or name files you have with -ModelDir." }
    }

    Say ''
    if (-not $same) { Say "Program: $($program.Count) files$($package.kernels | ForEach-Object { ", with the kernel $($_.name) $($_.version)" })" }
    foreach ($n in $kept) { Say "The kernel $n stays at version $($kernels[$n].Version), which is newer than the package's" }
    $plan | ForEach-Object { Say $_ }
    if ($changed) { Say "Settings: $file, port $($settings.port)$(if ($settings.defaultModel) { ", the model at the start is $($settings.defaultModel)" })" }
    if ($settings.host -and $settings.host -notin '127.0.0.1', 'localhost', '::1' -and -not $settings.apiKey) { Warn "The server listens on $($settings.host) without a key: everybody in your network can use it (apiKey in settings.json)." }
    if ($DryRun) { Say ''; Say 'This was a dry run: nothing was changed.'; return }
    if ($ask -and ($plan.Count -or -not $before) -and -not (Read-Yes 'Go on?' $true)) { Say 'Nothing was changed.'; return }

    # From here on things change. What a new model needs is downloaded while a server that runs goes on running
    $ran = $false
    $get = { param($parts) foreach ($f in $parts) { foreach ($x in $f.Part.files) { Get-ModelFile $f.Part $x } } }
    if ($before) { & $get $new }
    if (-not $same -or $install.Count) {
        $ran = Stop-OwnServer $Root -Force:$Force
        if ($ran) { Say 'The server has stopped.' }
    }
    if ($InPlace) { Clear-Earlier } elseif ($OldForm) { Save-Earlier }
    foreach ($name in $program | Sort-Object { $_ -eq 'package.json' }) {   # package.json last
        if ($name -match '^bin/kernels/([^/]+)/' -and $kept -contains $Matches[1]) { continue }
        Copy-Retrying (Join-Path $Source $name) (Join-Path $Root $name)
    }
    foreach ($k in $install.Values) { Install-Kernel $k }
    [void](New-Item -ItemType Directory -Force $theirs, (Join-Path $Root 'models'), (Join-Path $Root 'logs'))
    & $get $fetch
    if ($Verify) {
        foreach ($u in $used) { foreach ($x in $u.Part.files) {
            $path = Join-Path $u.At $x.name
            if (-not (Test-Path -LiteralPath $path)) { Warn "$path is missing."; continue }
            if (@($x.sha256) + @($x.sha256_also) -cnotcontains (Get-Sha256 $path)) { Warn "$path is not the file model.json names: another version, or damaged." }
        } }
    }
    if ($changed) { Write-Json $file $settings }
    if ($settings.models.Count) { Test-Settings $file }

    if (-not $NoShortcuts) {
        try { Add-Shortcuts $(if ($settings.port) { $settings.port } else { 8080 }) } catch { Warn "The shortcuts could not be made ($($_.Exception.Message.Trim())). start-nibbler.cmd in $Root starts the server." }
    }
    if ($NoAutostart) { Remove-Shortcuts $Root 'Startup' }

    Say ''
    Say "Nibbler $($package.version) is installed in $Root"
    if ($InPlace) { Say "It has taken the place of $(if ($before) { "version $($before.version)" } else { 'an earlier version' }). The settings of that one are kept in $($Rules.inPlace.settings)." }
    elseif ($OldForm) { Say "The settings there were those of an earlier version. They are kept in $($Rules.inPlace.settings)." }
    if ($taken | Where-Object { -not $_.IsHere }) { Say 'The earlier installations in other folders are untouched. Stop their servers before this one starts; when all is well, remove them with their own uninstallers - but keep model files this server uses there.' }
    if (-not $settings.models.Count) { Say 'No model is installed yet: run install.cmd there to add one.'; return }
    if ($NoStart -and -not $ran) { Say 'Start it with start-nibbler.cmd there.'; return }
    if ($same -and -not $ran -and (Get-OwnServer $Root)) { Say 'The server is running; it takes up changed settings when it starts again.'; return }
    Start-Installed
} finally { Remove-Item -LiteralPath $Temp -Recurse -Force -ErrorAction SilentlyContinue } }
