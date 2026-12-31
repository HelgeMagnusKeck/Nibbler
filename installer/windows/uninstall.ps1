# uninstall.ps1 - removes the server of this folder: the program, its settings, logs and saved conversations. The model
# files it downloaded stay unless they are asked for; model files that lie anywhere else are never touched.
#   -RemoveModels   remove the downloaded model files too
#   -Unattended     no questions; the model files stay
#   -DryRun         say what would be removed, and remove nothing
#   -Force          also when the server is answering requests
param([string]$Root = $PSScriptRoot, [switch]$RemoveModels, [switch]$Unattended, [switch]$DryRun, [switch]$Force)

. (Join-Path $PSScriptRoot 'installer\common.ps1')

Invoke-Main {
    $root = Get-Root $Root
    $package = Join-Path $root 'package.json'
    if (-not (Test-Path -LiteralPath $package) -or -not (Test-Ours (Read-Json $package))) {
        throw "$root holds no installation of this server."
    }
    if (Test-Path -LiteralPath (Join-Path $root 'SHA256SUMS')) { throw "$root is an unpacked package, not an installation: just delete it." }

    # The model files that came from this installer: the names in the kernels' model.json, and those it downloaded for
    # kernels that are gone
    $models = Join-Path $root 'models'
    $verified = Join-Path $models '.verified.json'
    $files = @(@(
        Get-ModelFiles $root @(Get-ChildItem -LiteralPath (Join-Path $root 'bin\kernels') -Directory -ErrorAction SilentlyContinue | ForEach-Object { $_.Name })
        if (Test-Path -LiteralPath $verified) { try { foreach ($name in (Read-Json $verified).Keys) { Get-OwnFile $root $name } } catch { Warn $_.Exception.Message } }
    ) | Sort-Object FullName -Unique)
    $size = Format-Size ($files | Measure-Object Length -Sum).Sum
    $program = @('bin', 'installer', 'logs', 'store', 'settings.json', 'settings.json.new', 'settings.earlier.json', 'LICENSE', 'INSTALL.txt', 'THIRD-PARTY-NOTICES.md',
        'install.cmd', 'install.ps1', 'start-nibbler.cmd', 'start-nibbler.ps1', 'stop-nibbler.cmd', 'stop-nibbler.ps1',
        'uninstall.cmd', 'uninstall.ps1', 'kernels.json', 'package.json' | ForEach-Object { Join-Path $root $_ } | Where-Object { Test-Path -LiteralPath $_ })

    Say "This removes the server in $root with its settings and saved conversations."
    if ($files -and -not $RemoveModels -and -not $Unattended -and -not $DryRun -and -not [Console]::IsInputRedirected) {
        $RemoveModels = (Read-Host "Remove the downloaded model files too ($size)? [y/N]") -match '^\s*y'
        if ((Read-Host 'Go on? [Y/n]') -match '^\s*n') { Say 'Nothing was removed.'; return }
    }
    if ($files) { Say $(if ($RemoveModels) { "The model files in $models go too: $size." } else { "The model files in $models stay: $size." }) }
    if ($DryRun) {
        $program | ForEach-Object { Say "  would remove $_" }
        if ($RemoveModels) { $files | ForEach-Object { Say "  would remove $($_.FullName)" } }
        return
    }

    if (Stop-OwnServer $root -Force:$Force) { Say 'The server has stopped.' }
    Remove-Shortcuts $root
    Set-Location ([IO.Path]::GetTempPath())   # a folder in which somebody stands cannot be removed
    if ($RemoveModels) {
        $files | Remove-Item -Force
        Remove-Item -LiteralPath $verified -Force -ErrorAction SilentlyContinue
    }
    Get-ChildItem -LiteralPath $models -Recurse -Force -Filter *.part -ErrorAction SilentlyContinue | Remove-Item -Force
    $program | ForEach-Object { Remove-Retrying $_ }
    Remove-EmptyFolders $models
    foreach ($f in $models, $root) {
        if ((Test-Path -LiteralPath $f) -and -not (Get-ChildItem -LiteralPath $f -Force)) { Remove-Item -LiteralPath $f -Force }
    }
    Say 'Removed.'
    if (Test-Path -LiteralPath $root) { Say "What is left in $root did not come from the installer or was kept." }
}
