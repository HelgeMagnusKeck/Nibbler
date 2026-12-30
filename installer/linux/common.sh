# common.sh - what install, uninstall, start and stop share: messages, and finding and stopping the server of this
# installation. Sourced by them, after `set -euo pipefail`.
MODELS_PY=$(dirname "${BASH_SOURCE[0]}")/models.py
UNIT=${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/nibbler.service

say() { printf '%s\n' "$*"; }
warn() { if [ -t 1 ]; then printf '\e[33mNote: %s\e[0m\n' "$*"; else printf 'Note: %s\n' "$*"; fi; }
die() { printf '\n%s\n' "$*" >&2; exit 1; }
json() { python3 -I "$MODELS_PY" "$@"; }
usage() { sed -n '2,/^$/{s/^# \{0,1\}//p}' "$1"; exit 0; }   # the comment at the top of the script

need() {
    local program
    for program in "$@"; do command -v "$program" > /dev/null || die "$program is not installed: sudo apt install $program"; done
}

get_root() {   # the folder named, or ""
    local root=${1:-${NIBBLER_SERVER_ROOT:-${XDG_DATA_HOME:-$HOME/.local/share}/nibbler}}
    root=$(realpath -ms -- "$root")
    case $root in / | "$HOME" | /usr | /opt | /etc | /var) die "$root is not a folder for a program alone: choose one inside it" ;; esac
    printf '%s' "$root"
}

# Only processes of this installation's program: another Nibbler on the computer is none of our business. After an
# update the system shows the old program as "(deleted)".
own_server() {   # root
    local p exe
    for p in /proc/[0-9]*; do
        exe=$(readlink "$p/exe" 2> /dev/null) || continue
        if [ "${exe% (deleted)}" = "$1/bin/nibbler" ] && [ "$(awk '/^State:/ { print $2 }' "$p/status" 2> /dev/null)" != Z ]; then echo "${p#/proc/}"; fi
    done
}

# Where the running server listens: its log knows, also when the settings have changed since it started.
address() {   # root
    local at host port
    at=$(grep -ao 'listening on http://[^ ]*:[0-9]*' "$1/logs/server.log" 2> /dev/null | tail -n 1 | sed 's/.*:\/\///') || at=''
    if [ -z "$at" ]; then
        host=$(json value "$1/settings.json" host 2> /dev/null) || host=''
        [ -n "$host" ] || host=$(json value "$1/settings.json" listen 2> /dev/null) || host=''   # in an earlier installation
        port=$(json value "$1/settings.json" port 2> /dev/null) || port=''
        at=${host:-127.0.0.1}:${port:-8080}
    fi
    case ${at%:*} in 0.0.0.0 | :: | '[::]') at=127.0.0.1:${at##*:} ;; esac
    printf '%s' "$at"
}

# Requests that run or wait; nothing when the server does not say. The key goes to curl on its standard input, not on
# its command line, which other users can read.
busy() {   # root
    local key answer
    key=$(json value "$1/settings.json" apiKey 2> /dev/null) || key=''
    ask() {   # path
        { if [ -n "$key" ]; then printf 'Authorization: Bearer %s\n' "$key"; fi; } |
            curl -fsS --noproxy '*' -m 5 -H @- "http://$(address "$root")$1" 2> /dev/null
    }
    local root=$1
    if answer=$(ask /v1/status); then printf '%s' "$answer" | json value /dev/stdin activity in_flight
    elif answer=$(ask /slots); then printf '%s' "$answer" | json slots; fi   # of an earlier installation
}

free_mib() { awk '/^MemAvailable:/ { print int($2 / 1024) }' /proc/meminfo; }

# Whether the service is this folder's: ours names it in a comment, that of an earlier installation in its command
our_unit() { [ -f "$UNIT" ] && { grep -qxF "# $1" "$UNIT" || earlier_unit "$1"; }; }   # root
earlier_unit() { [ -f "$UNIT" ] && grep -qF "ExecStart=\"$1/start-nibbler.sh\"" "$UNIT"; }

# Whether a package.json is this server's. That of an earlier installation, one server for one model, has another name in
# all but the case of its letters, and no kernel interface.
ours() { [ "$(json value "$1/package.json" name 2> /dev/null)" = nibbler ] && [ -n "$(json value "$1/package.json" interface 2> /dev/null)" ]; }   # root

# Stops this installation's server the clean way; fails when there was none. A server at work is left alone without
# force. It gets two minutes, because it finishes loading a model and saves conversations before it ends.
stop_own() {   # root, force (0 or 1)
    local pids pid n held free before t
    pids=$(own_server "$1")
    [ -n "$pids" ] || return 1
    if [ "$2" = 0 ]; then
        n=$(busy "$1")
        case $n in '' | 0) ;; *) die "The server is answering $n request(s). Try again when it is done, or use --force." ;; esac
    fi
    for pid in $pids; do
        held=$(awk '/^VmRSS:/ { print int($2 / 1024) }' "/proc/$pid/status" 2> /dev/null) || held=0
        if our_unit "$1" && [ "$(systemctl --user show -p MainPID --value nibbler.service 2> /dev/null)" = "$pid" ]; then
            systemctl --user stop --no-block nibbler.service   # else systemd would take the end for a crash
        else
            kill -TERM "$pid" 2> /dev/null || true
        fi
        t=$SECONDS
        while kill -0 "$pid" 2> /dev/null && [ "$(awk '/^State:/ { print $2 }' "/proc/$pid/status" 2> /dev/null)" != Z ]; do
            if [ $((SECONDS - t)) -ge 120 ]; then
                [ "$2" = 1 ] || die "The server (process $pid) has not ended after two minutes. --force ends it."
                kill -KILL "$pid" 2> /dev/null || true
            fi
            sleep 0.1
        done
        # Where the GPU shares the computer's memory, the driver gives a model's memory back only by and by, and a start
        # right after the stop would plan with too little
        if [ "${held:-0}" -gt 512 ]; then
            before=$(free_mib)
            for t in $(seq 30); do
                sleep 2
                free=$(free_mib)
                if [ $((free - before)) -lt 256 ]; then break; fi
                before=$free
            done
        fi
    done
}
