# gpus.ps1 - the installer's part about graphics cards: which this computer has, and how one is called. A model.json names
# the cards a model runs on as <maker>:<architecture>, "nvidia:12.1" (the compute capability) or "amd:gfx1151".
#
# A GPU here is a map: Id (such a text; nothing behind the colon: the architecture is not known), Name, Gib (its memory; 0:
# not told), Driver (the version of NVIDIA's; empty: not told).

# The oldest NVIDIA driver that runs what is built with CUDA 13.5
$NvidiaDriver = '616.41'

# Windows does not tell the architecture of AMD's cards, only the device id
$AmdDevices = [ordered]@{
    gfx1030 = '73A0 73A1 73A2 73A3 73A5 73A8 73A9 73AB 73AC 73AD 73AE 73AF 73BF'
    gfx1031 = '73C0 73C1 73C3 73DA 73DB 73DC 73DD 73DE 73DF'
    gfx1032 = '73E0 73E1 73E2 73E3 73E8 73E9 73EA 73EB 73EC 73ED 73EF 73FF'
    gfx1033 = '163F'
    gfx1034 = '7420 7421 7422 7423 7424 743F'
    gfx1035 = '164D 1681'
    gfx1100 = '7448 7449 744A 744B 744C 745E'
    gfx1101 = '7460 7461 7470 747E'
    gfx1102 = '73F0 7480 7481 7483 7487 7489 748B 7499 749F'
    gfx1150 = '150E'
    gfx1151 = '1586'
    gfx1152 = '1114'
    gfx1200 = '7590'
    gfx1201 = '7550 7551'
}

# GPUs written as "nvidia:12.1,65536,621.47", with the memory in MiB; the driver can be missing. A line of another form is
# none.
function ConvertFrom-GpuText([string[]]$Lines) {
    foreach ($line in $Lines) {
        if ($line -cmatch '^\s*([a-z]+:[a-z0-9.]*)\s*,\s*([^\s,]+)(?:\s*,\s*([0-9.]+))?') {
            $mib = 0.0
            [void][double]::TryParse($Matches[2], 'AllowDecimalPoint', [Globalization.CultureInfo]::InvariantCulture, [ref]$mib)
            @{ Id = $Matches[1]; Name = ''; Gib = $mib / 1024; Driver = "$($Matches[3])" }
        }
    }
}

function Get-NvidiaGpus {
    $smi = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $smi) { return }
    $out = (Invoke-Quiet $smi.Source @('--query-gpu=compute_cap,memory.total,driver_version', '--format=csv,noheader,nounits')).Out
    ConvertFrom-GpuText ($out -split "`r?`n" | ForEach-Object { "nvidia:$($_.Trim())" })
}

# The display adapters in the registry: Device, Name and Memory, each as it stands there
function Get-Adapters {
    foreach ($k in Get-ChildItem 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}' -ErrorAction SilentlyContinue) {
        if ($k.PSChildName -notmatch '^\d{4}$') { continue }
        @{ Device = $k.GetValue('MatchingDeviceId'); Name = $k.GetValue('DriverDesc'); Memory = $k.GetValue('HardwareInformation.qwMemorySize') }
    }
}

# One maker's among these adapters. $Devices: the device ids of each architecture; one that is not there has an unknown
# architecture. Windows keeps what it knew of a card that sat in another slot, so every device id counts once. The memory
# is a number, eight bytes, or missing.
function Select-Gpus($Adapters, [string]$Vendor, [string]$Maker, $Devices) {
    $seen = @{}
    foreach ($a in $Adapters) {
        if ("$($a.Device)" -notmatch "^PCI\\VEN_$Vendor&DEV_([0-9A-F]{4})" -or $seen[$Matches[1]]) { continue }
        $device = $Matches[1]
        $seen[$device] = $true
        $architecture = $Devices.Keys | Where-Object { ($Devices[$_] -split ' ') -contains $device }
        $size = $a.Memory
        if ($size -is [byte[]]) { $size = [BitConverter]::ToUInt64([byte[]]($size + (, [byte]0 * 8)), 0) }
        @{ Id = "${Maker}:$architecture"; Name = "$($a.Name)"; Gib = $(if ($size) { $size / 1GB } else { 0 }) }
    }
}

# This computer's graphics cards, NVIDIA's first. NIBBLER_GPU stands in for them in tests: "nvidia:12.1,65536", several with
# ; between them, or none.
function Get-Gpus {
    if ($env:NIBBLER_GPU) { return ConvertFrom-GpuText ($env:NIBBLER_GPU -split ';') }
    $adapters = @(Get-Adapters)
    $nvidia = @(Get-NvidiaGpus)
    if ($nvidia) { $nvidia } else { Select-Gpus $adapters '10DE' 'nvidia' @{} }   # the driver does not answer
    Select-Gpus $adapters '1002' 'amd' $AmdDevices
}

# Whether an NVIDIA card's driver is too old for the kernels. Not when its version is not known
function Test-OldDriver($Gpu) { $Gpu.Id -like 'nvidia:*' -and $Gpu.Driver -match '^\d+\.\d+' -and [version]$Gpu.Driver -lt [version]$NvidiaDriver }

# A graphics card for people. $Name: what it is called when its architecture is not known
function Get-GpuWords([string]$Id, [string]$Name) {
    $maker, $architecture = $Id -split ':', 2
    if (-not $architecture) { if ($Name) { $Name } else { $maker.ToUpper() } }
    elseif ($maker -eq 'nvidia') { "NVIDIA, compute capability $architecture" }
    else { "$($maker.ToUpper()), $architecture" }
}
