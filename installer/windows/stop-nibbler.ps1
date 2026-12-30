# stop-nibbler.ps1 - stops the server of this folder, and no other. Running requests end with an error, so a server at
# work is left alone without -Force; the conversations a model saves are saved.
param([switch]$Force)

. (Join-Path $PSScriptRoot 'installer\common.ps1')

Invoke-Main {
    if (Stop-OwnServer $PSScriptRoot -Force:$Force) { Say 'The server has stopped.' } else { Say 'The server is not running.' }
}
