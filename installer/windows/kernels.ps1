# kernels.ps1 - the installer's part about kernels: the list of those that can be had, their archives, and the kernels of
# an installation. docs/kernels.md in the server's repository says how all this is meant. The list and the archives come
# from elsewhere: names, addresses and checksums in them are looked at before they are used.
#
# A kernel here is a map: Name, Version, Folder, Described (its options as the server tells them; $null: it does not fit
# the server, or is not here), Unfit (why it does not fit), Model (its model.json), Offer (its entry on the list), Size
# (its archive's), Why (there is no Model).

$ListAddress = 'https://raw.githubusercontent.com/HelgeMagnusKeck/Nibbler/main/kernels.json'
# Where something may be downloaded from; the second form is this computer, for tests
$Address = '^(https://[^\s"]+|http://(127\.0\.0\.1|localhost|\[::1\])(:\d+)?/[^\s"]*)\z'
# package.json is copied last: it says which version the others are
$KernelFiles = 'kernel.dll', 'model.json', 'NOTICES.md', 'LICENSE', 'package.json'

function ConvertTo-Version([string]$Text) { if ($Text -match '^\d{1,9}\.\d{1,9}\.\d{1,9}\z') { [version]$Text } else { [version]'0.0.0' } }

# Downloads a file whole. $Patience: curl's options for how long it may take.
function Get-WebFile([string]$Url, [string]$To, [long]$Limit, [string[]]$Patience) {
    $r = Invoke-Quiet "$env:SystemRoot\System32\curl.exe" (@('-sS', '-gfL', '--proto', '=http,https', '--proto-redir', '=https',
        '--connect-timeout', '10', '--max-filesize', "$Limit") + $Patience + @('-o', $To, $Url))
    if ($r.Code) { throw "$($r.Err.Trim() -split "`r?`n" | Select-Object -Last 1) (curl's exit code $($r.Code))" }
}

# ---- What a model.json says ---------------------------------------------------------------------------------------

# A model.json with only the parts for this platform and card. Its names become paths, so they must be plain names.
function Limit-Model($Model, [string]$Kernel, [string]$From) {
    if ($Model.format -ne 1) { throw "$From has format $($Model.format), which this installer does not know." }
    if ($Model.kernel -cne $Kernel) { throw "$From is about the kernel '$($Model.kernel)', not $Kernel." }
    foreach ($key in 'title', 'about', 'license', 'parts') { if (-not $Model[$key]) { throw "$From has no $key." } }
    $its = Get-ModelGpu $Model
    $cards = @($(if ($its) { $its } elseif (-not (Get-UnsureGpu $Model)) { $Gpus }) | ForEach-Object { $_.Id })
    $parts = foreach ($p in $Model.parts) {
        foreach ($key in 'name', 'title', 'about', 'folder', 'required', 'option', 'files') { if ($null -eq $p[$key]) { throw "$From has a part without '$key'." } }
        foreach ($name in @($p.folder) + @($p.file | Where-Object { $_ }) + @($p.files | ForEach-Object { $_.name -split '/' })) {
            if ($name -notmatch $Plain) { throw "$From names '$name', which is no plain name." }
        }
        foreach ($f in $p.files) { if ($f.sha256 -cnotmatch '^[0-9a-f]{64}\z') { throw "$From has no checksum for $($f.name)." } }
        if ($p.platforms -and $p.platforms -notcontains $Platform) { continue }
        if ($p.gpus -and $cards -and -not ($p.gpus | Where-Object { $cards -contains $_ })) { continue }
        $p
    }
    $Model.parts = @($parts)
    $Model
}

# The graphics card a model runs on here: the first of this computer's that it names. Nothing: it names none of them
function Get-ModelGpu($Model) { $Gpus | Where-Object { $Model.gpus -contains $_.Id } | Select-Object -First 1 }

# The graphics card a model may run on: none is one that it names, and of this one, by a maker it names, the architecture
# is not known
function Get-UnsureGpu($Model) {
    if (Get-ModelGpu $Model) { return }
    $makers = @($Model.gpus | ForEach-Object { "$(($_ -split ':')[0]):" })
    $Gpus | Where-Object { $makers -contains $_.Id } | Select-Object -First 1
}

# Why a model is not for this computer; empty: it is, or nobody knows. Without a card, or with -Force, the card does not
# count.
function Get-Obstacle($Model) {
    if ($Model.platforms -and $Model.platforms -notcontains $Platform) { return "it is not made for $Platform" }
    if ($Model.gpus -and $Gpus -and -not $Force -and -not (Get-ModelGpu $Model) -and -not (Get-UnsureGpu $Model)) {
        return "it needs a graphics card of this kind: $(($Model.gpus | ForEach-Object { Get-GpuWords $_ }) -join ' or '); " +
            "this computer has: $(($Gpus | ForEach-Object { Get-GpuWords $_.Id $_.Name }) -join ' and ')"
    }
    $gpu = Get-ModelGpu $Model
    if ($gpu -and (Test-OldDriver $gpu) -and -not $Force) { return "it needs NVIDIA's driver $NvidiaDriver or newer, and this computer has $($gpu.Driver)" }
}

# ---- The list -----------------------------------------------------------------------------------------------------

# An entry of the list with its release for this server and platform. A release for others is not looked at closely: it
# may have a form that only their installers know.
function Read-Entry($Entry) {
    if ($Entry.name -isnot [string] -or $Entry.name -notmatch $Plain) { throw 'its name is no plain name' }
    if (-not $Entry.releases) { throw 'it has no release' }
    $title = $Entry.releases[0].model.title
    $e = @{ Name = $Entry.name; Title = $(if ($title) { "$title" } else { $Entry.name }); Version = ''; Model = $null; Why = ''
            Sums = @($Entry.releases | ForEach-Object { $_.packages.Values } | ForEach-Object { $_.sha256 } | Where-Object { $_ }) }
    $ours = @($Entry.releases | Where-Object { $_.interface -eq $Interface })
    $r = $ours | Where-Object { $_.packages.$Platform } | Select-Object -First 1
    if (-not $r) {
        $newer = $Entry.releases | Where-Object { $_.interface -gt $Interface -and $_.packages.$Platform }
        $e.Why = if ($ours) { "there is no version of its kernel for $Platform" } elseif ($newer) { 'its kernel needs a newer version of the server' }
                 else { 'there is no version of its kernel for this version of the server' }
        return $e
    }
    $e.Package = $p = $r.packages.$Platform
    $e.Version = $r.version
    if ($r.version -isnot [string] -or $r.version -notmatch '^\d+\.\d+\.\d+\z') { throw "'$($r.version)' is no version" }
    if ($p.url -isnot [string] -or $p.url -cnotmatch $Address) { throw "'$($p.url)' is no address to download from" }
    if ($p.sha256 -cnotmatch '^[0-9a-f]{64}\z' -or $p.size -isnot [ValueType] -or $p.size -le 0) { throw 'its archive has no size or no checksum' }
    $e.Model = Limit-Model $r.model $e.Name 'its model.json'
    $e
}

function Read-List([string]$From) {
    if ($From -match '^https?://') {
        if ($From -cnotmatch $Address) { throw 'it is no address to download from (https://)' }
        $file = Join-Path $Temp 'kernels.json'
        Get-WebFile $From $file 16MB @('--max-time', '20')
    } else { $file = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($From) }
    $list = Read-Json $file
    if ($list -isnot [Collections.IDictionary] -or $list.format -ne 1 -or $list.kernels -isnot [Collections.IList]) { throw 'it is not a list of kernels in format 1' }
    $entries = [ordered]@{}
    foreach ($k in $list.kernels) {
        try {
            $e = Read-Entry $k
            if ($entries.Contains($e.Name)) { throw 'it is there twice' }
            $entries[$e.Name] = $e
        } catch { Warn "The entry '$($k.name)' of the list of kernels is left out: $($_.Exception.Message.TrimEnd('.'))." }
    }
    $entries
}

$List = $null

# The list, read when something first needs it: the current one, or without a connection the copy that came with the
# server. NIBBLER_KERNEL_LIST names another one, and then only that one counts.
function Get-List {
    if ($null -eq $script:List) {
        $other = $env:NIBBLER_KERNEL_LIST
        try { $script:List = Read-List $(if ($other) { $other } else { $ListAddress }) }
        catch {
            $why = $_.Exception.Message.TrimEnd('.')
            if ($other) { throw "The list of kernels $other (NIBBLER_KERNEL_LIST) cannot be used: $why." }
            Warn "The current list of kernels cannot be had ($why). The copy that came with the server is used."
            $script:List = Read-List (Join-Path $Source 'kernels.json')
        }
    }
    $script:List
}

# ---- Looking at kernels -------------------------------------------------------------------------------------------

# The kernels in a folder with their options as the server itself reads them, and its sentences about the others
function Get-Described([string]$Folder) {
    $r = Invoke-Quiet $Exe @('--kernels', $Folder, '--describe')
    if ($r.Code -ne 0) { throw "$Exe does not run on this computer (exit code $($r.Code)): $($r.Err.Trim())" }
    @{ Kernels = @((ConvertTo-Map (ConvertFrom-Json $r.Out)).kernels); Said = @($r.Err -split "`r?`n" | Where-Object { $_ } | ForEach-Object { $_ -replace '^(warning|error): ' }) }
}

function Get-OtherInterface($Info) { if ($Info.interface -and $Info.interface -ne $Interface) { "it is made for version $($Info.interface) of the kernel interface, and this server has version $Interface" } }

function Read-KernelModel([string]$Folder, [string]$Name) {
    $file = Join-Path $Folder 'model.json'
    if (Test-Path -LiteralPath $file) { Limit-Model (Read-Json $file) $Name $file } else { New-Model $Name }
}

# What stands in for the model.json of a kernel without one
function New-Model([string]$Name) { [ordered]@{ kernel = $Name; title = $Name; options = [ordered]@{}; parts = @() } }

# The kernels of an installation or a package by name, also those that do not fit this server
function Read-Installed([string]$Folder) {
    $all = [ordered]@{}
    $r = Get-Described $Folder
    foreach ($d in @(Get-ChildItem -LiteralPath $Folder -Directory -ErrorAction SilentlyContinue)) {
        if (-not (Test-Path -LiteralPath (Join-Path $d.FullName 'kernel.dll'))) { continue }
        $file = Join-Path $d.FullName 'package.json'
        $info = $null
        if (Test-Path -LiteralPath $file) { try { $info = Read-Json $file } catch { Warn $_.Exception.Message } }
        $described = $r.Kernels | Where-Object { $_.name -eq $d.Name }
        $why = Get-OtherInterface $info
        if (-not $why) { $why = $r.Said | Where-Object { $_.Contains("\$($d.Name)\kernel.dll ") } | Select-Object -First 1 }
        if (-not $described -and -not $why) { continue }   # a folder with another name than its kernel's: the user's own doing
        $k = @{ Name = $d.Name; Version = $(if ($described) { $described.version } else { "$($info.version)" }); Folder = $d.FullName }
        if ($why) {
            $k.Unfit = $why.Replace("$($d.FullName)\", '')
            $k.Why = 'its kernel does not fit this version of the server'
        } else {
            $k.Described = $described
            try { $k.Model = Read-KernelModel $d.FullName $d.Name }
            catch { Warn "$($_.Exception.Message) The kernel is taken for one without a model.json."; $k.Model = New-Model $d.Name }
        }
        $all[$d.Name] = $k
    }
    $all
}

# Looks at a kernel in a folder or an archive: puts its files into a folder of their own and lets the server load it
# there, alone. Throws when it is none for this server.
function Read-Kernel([string]$From) {
    $place = Join-Path $Temp ([guid]::NewGuid().ToString('N').Substring(0, 8))
    $folder = $From
    if (Test-Path -LiteralPath $From -PathType Leaf) {
        $folder = Join-Path $place 'unpacked'
        [void](New-Item -ItemType Directory $folder)
        $tar = "$env:SystemRoot\System32\tar.exe"
        $names = Invoke-Quiet $tar @('-tf', $From)
        if ($names.Out -split "`r?`n" | Where-Object { $_ -match '(^|[\\/])\.\.([\\/]|$)|^[\\/]|:' }) { throw "$From has names in it that lead out of its folder. It is not unpacked." }
        if ($names.Code -or (Invoke-Quiet $tar @('-xf', $From, '-C', $folder)).Code) { throw "$From cannot be unpacked." }
    }
    $found = @(Get-ChildItem -LiteralPath $folder -Recurse -Filter kernel.dll -File)
    if ($found.Count -ne 1) { throw "$From has $($found.Count) files named kernel.dll, not one: a kernel for this system is one such file." }
    $alone = Join-Path $place 'kernels\kernel'
    foreach ($f in $KernelFiles) {
        $file = Join-Path $found[0].DirectoryName $f
        if (Test-Path -LiteralPath $file) { Copy-Retrying $file (Join-Path $alone $f) }
    }
    $info = Join-Path $alone 'package.json'
    $why = if (Test-Path -LiteralPath $info) { Get-OtherInterface (Read-Json $info) }
    if (-not $why) {
        $r = Get-Described (Split-Path -Parent $alone)
        if (-not $r.Kernels) { $why = ($r.Said -join ' ').Replace("$alone\", '') }
    }
    if ($why) { throw "The server cannot use the kernel in ${From}: $why." }
    $k = $r.Kernels[0]
    if ($k.name -notmatch $Plain) { throw "The kernel calls itself '$($k.name)', which cannot be the name of a folder." }
    @{ Name = $k.name; Version = $k.version; Folder = $alone; Described = $k; Model = Read-KernelModel $alone $k.name }
}

# Downloads a kernel of the list and looks at it. Throws, and has changed nothing, when it is not what the list says.
function Get-ListedKernel($Offer) {
    $title = "$($Offer.Name) $($Offer.Version)"
    Say "  downloading the kernel $title ($(Format-Size $Offer.Package.size))"
    $file = Join-Path $Temp "$($Offer.Name).archive"
    try { Get-WebFile $Offer.Package.url $file $Offer.Package.size @('--retry', '2', '--speed-limit', '1024', '--speed-time', '30') }
    catch { throw "The kernel $title could not be downloaded from $($Offer.Package.url): $($_.Exception.Message.TrimEnd('.'))." }
    if ((Get-Item -LiteralPath $file).Length -ne $Offer.Package.size -or (Get-Sha256 $file) -cne $Offer.Package.sha256) {
        throw "The kernel $title arrived damaged, or is another file than the one on the list: its checksum is not right."
    }
    $k = Read-Kernel $file
    if ($k.Name -cne $Offer.Name -or $k.Version -ne $Offer.Version) { throw "The archive of the kernel $title has another one in it: $($k.Name) $($k.Version)." }
    $k.Offer = $Offer
    $k.Size = $Offer.Package.size
    $k
}

# ---- Choosing and changing kernels --------------------------------------------------------------------------------

# Puts the entries of the list beside the kernels that are here, which stay as they are when they can be used
function Add-Offers($Kernels) {
    foreach ($o in (Get-List).Values) {
        $k = $Kernels[$o.Name]
        if ($k.Described) { continue }
        if (-not $k) { $k = $Kernels[$o.Name] = @{ Name = $o.Name } }
        $k.Offer = $o
        $k.Why = $o.Why
        if ($k.Version -and -not $o.Why -and (ConvertTo-Version $o.Version) -lt (ConvertTo-Version $k.Version)) { $k.Why = "the list has only $($o.Version) of its kernel, and $($k.Version) is installed" }
        $k.Model = if (-not $k.Why) { $o.Model }
    }
}

# Kernels that are here and have a newer version on the list, or do not fit and have one that does: $Replace gets the new
# kernel and the one it replaces. One that cannot be had stays as it is; its name is returned.
function Update-Kernels($Kernels, [scriptblock]$Replace) {
    foreach ($k in @($Kernels.Values)) {
        $o = (Get-List)[$k.Name]
        if (-not $o.Model) { continue }
        $newer = (ConvertTo-Version $o.Version).CompareTo((ConvertTo-Version $k.Version))
        if ($newer -lt 0 -or ($newer -eq 0 -and $k.Described)) { continue }
        $why = Get-Obstacle $o.Model
        try {
            if ($why) { throw "The kernel $($k.Name) $($o.Version) is not for this computer: $why." }
            & $Replace (Get-ListedKernel $o) $k
        } catch { Warn "$($_.Exception.Message) The kernel $($k.Name) $($k.Version) stays as it is."; $k.Name }
    }
}

# Copies a kernel into the installation. A file the new version does not have goes.
function Install-Kernel($Kernel) {
    $to = Join-Path $Root "bin\kernels\$($Kernel.Name)"
    foreach ($f in $KernelFiles) {
        $file = Join-Path $Kernel.Folder $f
        if (Test-Path -LiteralPath $file) { Copy-Retrying $file (Join-Path $to $f) } else { Remove-Retrying (Join-Path $to $f) }
    }
}

# -RemoveKernel: takes kernels out of the installation and their models out of the settings, with -RemoveModels also the
# model files in the installation's own folder that no other model uses. $Package: the installation's package.json.
function Remove-Kernels([string[]]$Names, $Package, [bool]$Ask) {
    $theirs = Join-Path $Root 'bin\kernels'
    $there = @(Get-ChildItem -LiteralPath $theirs -Directory -ErrorAction SilentlyContinue | ForEach-Object { $_.Name })
    foreach ($n in $Names) {
        if ($there -notcontains $n) { throw "There is no kernel $n in $Root. There are: $($there -join ', ')." }
        if ($Package.kernels | Where-Object { $_.name -eq $n }) { throw "The kernel $n is the server's default kernel: it belongs to the server and cannot be removed." }
    }
    $settingsFile = Join-Path $Root 'settings.json'
    $settings = if (Test-Path -LiteralPath $settingsFile) { Read-Json $settingsFile } else { [ordered]@{} }
    $gone, $stay = (New-Object Collections.ArrayList), (New-Object Collections.ArrayList)
    $nameOf = { param($Entry) if ($Entry.name) { $Entry.name } else { $Entry.kernel } }
    foreach ($m in $settings.models) {
        if ($Names -contains $(if ($m.kernel) { $m.kernel } else { $m.name })) { [void]$gone.Add($m) } else { [void]$stay.Add($m) }
    }
    $paths = { param($Entries) foreach ($m in $Entries) { @($m.dir) + @($m.options.Values) | Where-Object { $_ -is [string] -and $_ -match '^([A-Za-z]:|[\\/])[\\/][^"<>|*?]+\z' } | ForEach-Object { Get-Full $_ } } }
    $used = @(& $paths $stay) + @(Get-ModelFiles $Root ($there | Where-Object { $Names -notcontains $_ }) | ForEach-Object { $_.FullName })
    $files = @(Get-ModelFiles $Root $Names | Where-Object { $f = $_.FullName; -not ($used | Where-Object { $_ -eq $f -or (Test-Inside $f $_) }) })
    $size = Format-Size ($files | Measure-Object Length -Sum).Sum
    $places = @(& $paths $gone | Where-Object { $at = $_; (Test-Path -LiteralPath $at) -and -not ($files | Where-Object { $_.FullName -eq $at -or (Test-Inside $_.FullName $at) }) } | Select-Object -Unique)

    if ($files -and -not $RemoveModels -and $Ask) { $script:RemoveModels = Read-Yes "Remove the downloaded model files of $($Names -join ', ') too ($size)?" $false }
    Say ''
    foreach ($n in $Names) { Say "Remove the kernel $n" }
    foreach ($m in $gone) { Say "Take the model $(& $nameOf $m) out of the settings" }
    if ($files) {
        $folders = ($files | ForEach-Object { $_.DirectoryName } | Select-Object -Unique) -join ', '
        Say $(if ($RemoveModels) { "Delete the downloaded model files in ${folders}: $size" } else { "The downloaded model files stay in ${folders}: $size. (-RemoveModels deletes them too.)" })
    }
    if ($places) { Say "These stay, because they are your own or another kernel uses them: $($places -join ', ')" }
    if ($gone | Where-Object { (& $nameOf $_) -eq $settings.defaultModel }) {
        $settings['defaultModel'] = if ($stay.Count) { & $nameOf $stay[0] } else { '' }
        if ($stay.Count) { Say "The model at the start is $($settings.defaultModel)" }
    }
    $settings['models'] = $stay
    if ($DryRun) { Say ''; Say 'This was a dry run: nothing was changed.'; return }
    if ($Ask -and -not (Read-Yes 'Go on?' $true)) { Say 'Nothing was changed.'; return }

    $ran = Stop-OwnServer $Root -Force:$Force
    if ($ran) { Say 'The server has stopped.' }
    if ($gone.Count) { Write-Json $settingsFile $settings }
    foreach ($n in $Names) { Remove-Retrying (Join-Path $theirs $n) }
    if ($RemoveModels) {
        $files | ForEach-Object { Remove-Retrying $_.FullName }
        Remove-EmptyFolders (Join-Path $Root 'models')
    }
    Say 'Removed.'
    if (-not $stay.Count) { Say 'No model is installed any more: run install.cmd there to add one.'; return }
    Test-Settings $settingsFile
    if ($ran -and -not $NoStart) { Start-Installed }
}
