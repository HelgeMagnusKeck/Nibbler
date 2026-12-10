# build-release.ps1 - builds nibbler.exe for other laptops into build\relbuild: NIBBLER_RELEASE on (no development
# folders compiled in, src/model/paths.h; no CUDA -lineinfo, whose line tables carry the source files' full paths),
# only the server and what it links. Then tools\release\package.ps1 makes the zip from it.
# Plain ASCII source; runs in Windows PowerShell 5.1 and pwsh 7.
#   build-release.ps1
param([string]$Name = 'relbuild')

$Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
# The components nibbler.exe needs (the test programs and labs are not built).
$Components = 'src/gpu+src/json+src/net+src/text+src/chat+src/model+src/load+src/kern/prod+src/kern/moe+src/kern/gdn+' +
              'src/kern/qsa+src/kern/hc+src/kern/head+src/kern/draft+src/kern/ple+src/engine+src/server'
$before = $env:NIBBLER_CMAKE_ARGS
$env:NIBBLER_CMAKE_ARGS = '-DNIBBLER_RELEASE=ON'
try {
    # A build folder made without the option would keep its old cache: start it fresh.
    $bd = Join-Path $Repo "build\$Name"
    if (Test-Path -LiteralPath (Join-Path $bd 'CMakeCache.txt')) { Remove-Item -LiteralPath $bd -Recurse -Force }
    & cmd.exe /c "`"$Repo\build.cmd`" $Name $Components nibbler"
    if ($LASTEXITCODE -ne 0) { Write-Host "The release build failed (exit $LASTEXITCODE)." -ForegroundColor Red; exit 1 }
} finally { $env:NIBBLER_CMAKE_ARGS = $before }
Write-Host "Release build: $bd\bin\nibbler.exe" -ForegroundColor Green
