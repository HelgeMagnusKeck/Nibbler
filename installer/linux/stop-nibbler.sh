#!/bin/bash
# stop-nibbler.sh - stops the server of this folder, and no other. Running requests end with an error, so a server at
# work is left alone without --force; the conversations a model saves are saved.

set -euo pipefail
HERE=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)
. "$HERE/installer/common.sh"

main() {
    local force=0
    case ${1:-} in --force) force=1 ;; -h | --help) usage "$HERE/stop-nibbler.sh" ;; '') ;; *) die "stop-nibbler.sh does not know $1" ;; esac
    if [ -z "$(own_server "$HERE")" ]; then say 'The server is not running.'; return; fi
    stop_own "$HERE" "$force"
    say 'The server has stopped.'
}

main "$@"
