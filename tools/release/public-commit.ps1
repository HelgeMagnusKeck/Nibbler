# public-commit.ps1 - prepares the next commit of the public GitHub repository in a temporary folder and pushes
# nothing. export.ps1 writes the cleaned tree of a commit (it fails if a private string is left), a fresh clone of
# the public repository takes the tree over (robocopy /MIR, its .git kept), and the commit gets the author of the
# clone's last commit: the owner's name with the GitHub noreply address, never this machine's git identity. There is
# no permanent copy of the public tree on the build machine. The owner pushes when publishing (docs\release.md).
# Plain ASCII source; runs in Windows PowerShell 5.1 and pwsh 7.
#   public-commit.ps1 -Message "Nibbler 0.1.3"
#   public-commit.ps1 -Message "README: ..." -Commit master -ModelDir <models>\qwen4-nvfp4
param(
    [Parameter(Mandatory = $true)][string]$Message,
    [string]$Commit = 'master',
    [string]$Remote = 'https://github.com/HelgeMagnusKeck/Nibbler.git',
    [string]$Work = '',          # a new folder for the export and the clone; empty: one under %TEMP%
    [string]$ModelDir = '',      # the checkpoint folder (its tokenizer rebuilds tests\text\golden.bin); empty: export.ps1's
    [string]$Python = ''         # Python with the regex module; empty: export.ps1's
)

function Say([string]$Text, [string]$Color = 'Gray') { Write-Host $Text -ForegroundColor $Color }

if (-not $Work) { $Work = Join-Path $env:TEMP ('nibbler-public-' + [guid]::NewGuid().ToString('N').Substring(0, 8)) }
if (Test-Path -LiteralPath $Work) { Say "$Work exists; give a new folder." Red; exit 1 }
New-Item -ItemType Directory -Path $Work | Out-Null
$tree = Join-Path $Work 'export'
$clone = Join-Path $Work 'public'

# 1. The cleaned tree, in a process of its own (its exit code is the export's verdict)
$shell = (Get-Process -Id $PID).Path
$exportArgs = @('-NoProfile', '-File', (Join-Path $PSScriptRoot 'export.ps1'), '-Out', $tree, '-Commit', $Commit)
if ($ModelDir) { $exportArgs += @('-ModelDir', $ModelDir) }
if ($Python) { $exportArgs += @('-Python', $Python) }
& $shell @exportArgs
if ($LASTEXITCODE -ne 0) { Say "export.ps1 failed (exit $LASTEXITCODE); nothing else done. Folder: $Work" Red; exit 1 }

# 2. The public repository as it is now
& git clone -q $Remote $clone
if ($LASTEXITCODE -ne 0) { Say "git clone $Remote failed. Folder: $Work" Red; exit 1 }

# 3. The clone's files become the export's (added, changed and deleted files; .git stays)
& robocopy $tree $clone /MIR /XD .git /NFL /NDL /NJH /NJS /NP | Out-Null
if ($LASTEXITCODE -ge 8) { Say "robocopy failed (exit $LASTEXITCODE). Folder: $Work" Red; exit 1 }

# 4. The commit, with the author of the public history's last commit (a GitHub noreply address only)
& git -C $clone add -A
if (-not (& git -C $clone status --porcelain)) { Say 'The public repository already has this tree: nothing to commit.' Yellow; exit 0 }
$name = (& git -C $clone log -1 --format=%an | Out-String).Trim()
$mail = (& git -C $clone log -1 --format=%ae | Out-String).Trim()
if ($mail -notlike '*@users.noreply.github.com') {
    Say "The last public commit's author address is not a GitHub noreply address; not committing. Folder: $Work" Red; exit 1
}
& git -C $clone -c "user.name=$name" -c "user.email=$mail" commit -q -m $Message
if ($LASTEXITCODE -ne 0) { Say "git commit failed. Folder: $Work" Red; exit 1 }

& git -C $clone --no-pager show --stat --format='%h %an <%ae>%n%n%B' HEAD
Say ''
Say "Ready, NOT pushed: $clone" Green
Say "To publish (the owner's decision): git -C `"$clone`" push origin main"
Say "Then delete $Work."
