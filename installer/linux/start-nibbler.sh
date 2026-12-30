#!/bin/bash
# start-nibbler.sh - starts the server of this folder with settings.json and waits until it is ready. It goes on when
# this terminal closes; its messages go to logs/server.log. stop-nibbler.sh ends it. Where install.sh --autostart has
# made it a service, the service is started.
#   --foreground   stay in this terminal and show the messages here; Ctrl+C stops the server

set -euo pipefail
HERE=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)
. "$HERE/installer/common.sh"

main() {
    local foreground=0 pid log=$HERE/logs/server.log shown=0 size
    case ${1:-} in --foreground) foreground=1 ;; -h | --help) usage "$HERE/start-nibbler.sh" ;; '') ;; *) die "start-nibbler.sh does not know $1" ;; esac
    [ -x "$HERE/bin/nibbler" ] || die "There is no $HERE/bin/nibbler. Install the server first (INSTALL.txt)."
    [ -f "$HERE/settings.json" ] || die 'There is no settings.json yet, because no model is installed. "./install.sh" in this folder adds one.'
    pid=$(own_server "$HERE" | head -n 1)
    if [ -n "$pid" ]; then say "The server is already running (process $pid): http://$(address "$HERE")"; return; fi
    mkdir -p "$HERE/logs"
    if [ -f "$log" ]; then mv -f "$log" "$HERE/logs/server.1.log"; fi
    if [ "$foreground" = 1 ]; then exec "$HERE/bin/nibbler" --settings "$HERE/settings.json"; fi

    : > "$log"
    if our_unit "$HERE"; then
        systemctl --user start nibbler.service || die 'The service did not start: systemctl --user status nibbler.service'
        pid=$(systemctl --user show -p MainPID --value nibbler.service)
    else
        # In a session of its own, without this terminal: closing it does not reach the server
        setsid nohup "$HERE/bin/nibbler" --settings "$HERE/settings.json" > "$log" 2>&1 < /dev/null &
        pid=$!
    fi
    while true; do
        # Looked at before the log is shown, so that what decides is shown too
        local ended=0 ready=0
        kill -0 "$pid" 2> /dev/null || ended=1
        if grep -aq ' is ready on ' "$log"; then ready=1; fi
        size=$(stat -c %s "$log")
        if [ "$size" -gt "$shown" ]; then
            tail -c "+$((shown + 1))" "$log" | head -c "$((size - shown))"
            shown=$size
        fi
        if [ "$ready" = 1 ]; then break; fi
        if [ "$ended" = 1 ]; then die "The server ended while starting. Its messages are in $log"; fi
        sleep 0.1
    done
    say "The dashboard: http://$(address "$HERE")/   To stop the server: stop-nibbler.sh"
}

main "$@"
