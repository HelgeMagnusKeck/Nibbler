#!/bin/bash
# uninstall.sh - removes the server of this folder: the program, its settings, logs and saved conversations. The model
# files it downloaded stay unless they are asked for; model files that lie anywhere else are never touched.
#   --remove-models   remove the downloaded model files too
#   --unattended      no questions; the model files stay
#   --dry-run         say what would be removed, and remove nothing
#   --force           also when the server is answering requests
#   --root <folder>   another installation than the one this file lies in

set -euo pipefail
HERE=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)
. "$HERE/installer/common.sh"

main() {
    local root=$HERE remove=0 unattended=0 dry=0 force=0 f n size=0 a
    while [ $# -gt 0 ]; do
        case $1 in
            --remove-models) remove=1 ;; --unattended) unattended=1 ;; --dry-run) dry=1 ;; --force) force=1 ;;
            --root) [ $# -gt 1 ] || die '--root needs a folder'; root=$2; shift ;;
            -h | --help) usage "$HERE/uninstall.sh" ;;
            *) die "uninstall.sh does not know $1" ;;
        esac
        shift
    done
    root=$(get_root "$root")
    ours "$root" || die "$root holds no installation of this server."
    [ ! -f "$root/SHA256SUMS" ] || die "$root is an unpacked package, not an installation: just delete it."

    # The model files that came from this installer: the names in the kernels' model.json, and those it downloaded for
    # kernels that are gone
    local files=() program=()
    mapfile -t files < <(json uninstall "$root")
    for f in "${files[@]}"; do size=$((size + $(stat -c %s -- "$f"))); done
    size=$(awk -v b="$size" 'BEGIN { printf "%.1f GB", b / 1e9 }')
    for f in bin installer logs store settings.json settings.json.new settings.earlier.json LICENSE INSTALL.txt THIRD-PARTY-NOTICES.md install.sh \
        start-nibbler.sh stop-nibbler.sh uninstall.sh kernels.json package.json; do
        if [ -e "$root/$f" ]; then program+=("$root/$f"); fi
    done

    say "This removes the server in $root with its settings and saved conversations."
    if [ ${#files[@]} -gt 0 ] && [ "$remove$unattended$dry" = 000 ] && [ -t 0 ]; then
        read -r -p "Remove the downloaded model files too ($size)? [y/N] " a
        case $a in [yY]*) remove=1 ;; esac
        read -r -p 'Go on? [Y/n] ' a
        case $a in [nN]*) say 'Nothing was removed.'; return ;; esac
    fi
    if [ ${#files[@]} -gt 0 ]; then
        if [ "$remove" = 1 ]; then say "The model files in $root/models go too: $size."; else say "The model files in $root/models stay: $size."; fi
    fi
    if [ "$dry" = 1 ]; then
        for f in "${program[@]}"; do say "  would remove $f"; done
        if [ "$remove" = 1 ]; then for f in "${files[@]}"; do say "  would remove $f"; done; fi
        return
    fi

    if [ -n "$(own_server "$root")" ]; then stop_own "$root" "$force"; say 'The server has stopped.'; fi
    if our_unit "$root"; then
        systemctl --user disable --quiet nibbler.service 2> /dev/null || true
        rm -f -- "$UNIT"
        systemctl --user daemon-reload 2> /dev/null || true
    fi
    cd /
    if [ "$remove" = 1 ]; then
        for f in "${files[@]}"; do rm -f -- "$f"; done
        rm -f -- "$root/models/.verified.json"
    fi
    if [ -d "$root/models" ]; then find "$root/models" -name '*.part' -type f -delete; fi
    rm -rf -- "${program[@]}"
    if [ -d "$root/models" ]; then find "$root/models" -type d -empty -delete; fi
    rmdir -- "$root" 2> /dev/null || true
    say 'Removed.'
    if [ -d "$root" ]; then say "What is left in $root did not come from the installer or was kept."; fi
}

main "$@"; exit   # bash reads a script as it goes, and this one is gone by now
