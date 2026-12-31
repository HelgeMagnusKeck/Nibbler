#!/bin/bash
# install.sh - installs the server from the unpacked package it lies in, updates an installation, or changes its models and
# kernels (then also from the installation's own copy of this file). Kernels come from the list of kernels, model files
# from Hugging Face or from where they already are; all are checked against the checksums in the list and in model.json.
#
#   install.sh                                       asks which models to install, and updates the kernels
#   install.sh --models qwen4,cascade3               these, without a question about them; all: every one this computer
#                                                    can run; none: only the program
#   install.sh --model-dir qwen4=/data/qwen4         the model's files are there: nothing is downloaded or copied. May be
#                                                    given several times; qwen4/drafter=<path> names one part
#   install.sh --with qwen4/w4 --without nano5/trunk4    parts a model can do without
#   install.sh --default-model qwen4 --port 8085     the model that is loaded at the start; the port (8085)
#   install.sh --update-kernels                      brings the installed kernels to their newest version for this server
#   install.sh --remove-kernel cascade3              removes kernels and takes their models out of the settings;
#              --remove-models                       with it: deletes their downloaded model files too
#   install.sh --add-kernel <folder, zip, tar.gz>    a kernel that is not on the list. It is a program: it can do what you
#                                                    can
#   install.sh --dry-run                             says what would be done, and changes nothing
#   --root <folder>          where the server goes (~/.local/share/nibbler, or NIBBLER_SERVER_ROOT)
#   --no-start
#   --autostart              a service of your user (systemd) that starts with the computer; --no-autostart removes it
#   --unattended             no questions: without --models no model is added
#   --verify                 compute the checksums again, of the files in folders of your own too
#   --no-convert             leave the settings of the earlier installations, one for each model, alone. The one in the same
#                            folder is replaced all the same; its settings are kept as settings.earlier.json
#   --earlier-in <folder>    where those are (~/.local/share)
#   --force                  also when the server is answering requests, or the graphics card is one a model does not run on
# NIBBLER_KERNEL_LIST names another list of kernels, an address or a file.

set -euo pipefail
HERE=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)
. "$HERE/installer/common.sh"

platform() {
    case $(uname -m) in aarch64 | arm64) echo linux-arm64 ;; x86_64) echo linux-x64 ;; *) die "This server is not made for $(uname -m)." ;; esac
}

unit_word() {   # a word of a unit file: systemd replaces % and $ and reads \ and "
    local w=${1//\\/\\\\}
    w=${w//\"/\\\"}; w=${w//%/%%}; w=${w//\$/\$\$}
    printf '"%s"' "$w"
}

write_unit() {   # root
    mkdir -p "$(dirname "$UNIT")"
    cat > "$UNIT" << EOF2
# $1
[Unit]
Description=Nibbler, a server for large language models

[Service]
ExecStart=$(unit_word "$1/bin/nibbler") --settings $(unit_word "$1/settings.json")
StandardOutput=append:${1//%/%%}/logs/server.log
StandardError=append:${1//%/%%}/logs/server.log
TimeoutStopSec=150
Restart=on-failure
RestartSec=10

[Install]
WantedBy=default.target
EOF2
}

test_settings() {   # root: lets the installed server read the settings and says what it could not load
    "$1/bin/nibbler" --settings "$1/settings.json" --plan > "$TEMP_DIR/need.json" 2> "$TEMP_DIR/need.txt" || sed -n 's/^error: /Note: /p' "$TEMP_DIR/need.txt"
}

remove_kernels() {   # root, dry, force, start
    local ran=0
    json remove "$TEMP_DIR/request.json"
    if [ "$2" = 1 ]; then say; say 'This was a dry run: nothing was changed.'; return; fi
    [ "$(json value "$TEMP_DIR/plan.json" go)" = true ] || return 0
    if [ -n "$(own_server "$1")" ]; then
        stop_own "$1" "$3"
        ran=1
        say 'The server has stopped.'
    fi
    json removed "$TEMP_DIR/plan.json"
    say 'Removed.'
    if [ "$(json value "$TEMP_DIR/plan.json" models)" = 0 ]; then say 'No model is installed any more: run install.sh there to add one.'; return; fi
    test_settings "$1"
    if [ "$ran$4" = 11 ]; then "$1/start-nibbler.sh" || die 'The kernel was removed, but the server did not start again.'; fi
}

# Whether the folder holds an earlier installation, which this server takes the place of. A very old one had no
# package.json, and some people deleted it; models.json was never this server's.
in_place() {   # root, whether its settings are in the earlier form
    if [ -f "$1/package.json" ]; then [ "$(json value "$1/package.json" name)" = "$(json value "$RULES" inPlace package)" ] && ! ours "$1"
    else { [ "$2" = 1 ] || [ -f "$1/models.json" ]; } && [ -f "$1/bin/nibbler" ]; fi
}

# Gives the earlier installation's settings.json another name.
save_earlier() {   # root
    if [ -f "$1/settings.json" ]; then mv -f -- "$1/settings.json" "$1/$(json value "$RULES" inPlace settings)"; fi
}

# Makes room for this server in an earlier installation: its settings get another name, and what has no successor goes. The
# model files stay. WAS_SERVICE: it started by itself.
clear_earlier() {   # root
    local f
    save_earlier "$1"
    while read -r f; do rm -f -- "$1/$f"; done < <(json lines "$RULES" inPlace linux)
    find "$1/bin" -maxdepth 1 -type f -delete
    if earlier_unit "$1"; then
        if [ -e "$(dirname "$UNIT")/default.target.wants/nibbler.service" ]; then WAS_SERVICE=1; fi
        systemctl --user disable --quiet nibbler.service 2> /dev/null || true
        rm -f -- "$UNIT"
        systemctl --user daemon-reload 2> /dev/null || true
    fi
}

main() {
    local root='' port=0 default='' add='' earlier=${XDG_DATA_HOME:-$HOME/.local/share} convert=1 start=1 auto=0 no_auto=0 dry=0
    local unattended=0 verify=0 force=0 update=0 remove_models=0 models=() dirs=() with=() without=() remove=() o v
    while [ $# -gt 0 ]; do
        o=$1
        shift
        case $o in
            --root=* | --models=* | --model-dir=* | --with=* | --without=* | --default-model=* | --port=* | --add-kernel=* | --remove-kernel=* | --earlier-in=*)
                v=${o#*=}; o=${o%%=*} ;;
            --root | --models | --model-dir | --with | --without | --default-model | --port | --add-kernel | --remove-kernel | --earlier-in)
                [ $# -gt 0 ] || die "$o needs a value"
                v=$1; shift ;;
        esac
        case $o in
            --root) root=$v ;; --models) models+=("$v") ;; --with) with+=("$v") ;; --without) without+=("$v") ;;
            --remove-kernel) remove+=("$v") ;; --remove-models) remove_models=1 ;; --update-kernels) update=1 ;;
            --model-dir)
                case $v in *=?*) ;; *) die "--model-dir $v: write it as <kernel>=<folder>" ;; esac
                dirs+=("${v%%=*}=$(realpath -ms -- "${v#*=}")") ;;
            --default-model) default=$v ;; --add-kernel) add=$(realpath -ms -- "$v") ;; --earlier-in) earlier=$(realpath -ms -- "$v") ;;
            --port)
                case $v in '' | *[!0-9]*) die "--port: $v is not a port number" ;; esac
                port=$((10#$v)) ;;
            --no-convert) convert=0 ;; --no-start) start=0 ;; --autostart) auto=1 ;; --no-autostart) no_auto=1 ;; --dry-run) dry=1 ;;
            --unattended) unattended=1 ;; --verify) verify=1 ;; --force) force=1 ;;
            -h | --help) usage "$HERE/install.sh" ;;
            *) die "install.sh does not know $o; --help names what it knows" ;;
        esac
    done
    need python3 curl
    [ "$(id -u)" != 0 ] || [ -n "$root" ] || die 'Run this as yourself, not with sudo: the server goes into your own folder and needs no rights of root. (--root <folder> if you mean it.)'
    root=$(get_root "$root")
    if [ ${#remove[@]} -gt 0 ]; then
        [ "$((${#models[@]} + ${#dirs[@]} + ${#with[@]} + ${#without[@]} + port + update))$default$add" = 0 ] ||
            die '--remove-kernel cannot be used together with an option that adds or changes something.'
    elif [ "$remove_models" = 1 ]; then die '--remove-models belongs to --remove-kernel. All of the server is removed by uninstall.sh.'; fi
    local same=0 plat version p name
    if [ "$root" = "$HERE" ]; then same=1; fi
    [ -f "$HERE/package.json" ] || die "$HERE is not a package of the server: package.json is missing."
    plat=$(platform)
    p=$(json value "$HERE/package.json" platform)
    [ "$p" = "$plat" ] || die "This package is for $p, and this computer is $plat. Download the package with that name."
    if [ "$same" = 0 ] && [ ${#remove[@]} = 0 ]; then
        [ -f "$HERE/SHA256SUMS" ] || die "$HERE is not a complete package: SHA256SUMS is missing. Unpack the whole archive and run install.sh there."
        (cd "$HERE" && sha256sum --check --quiet --strict SHA256SUMS) || die 'The package is damaged: files are missing or changed. Download and unpack it again.'
    fi
    if ldd "$HERE/bin/nibbler" 2> /dev/null | grep -q 'libcurl.*not found'; then die 'The server needs libcurl, which is not installed: sudo apt install libcurl4t64'; fi

    # The place
    local before='' in_place=0 old_form
    RULES=$HERE/installer/earlier-settings.json
    old_form=$(json old-form "$root/settings.json" "$RULES")
    if in_place "$root" "$old_form"; then in_place=1; fi
    version=$(json value "$HERE/package.json" version)
    if [ -f "$root/package.json" ]; then
        name=$(json value "$root/package.json" name)
        [ "$in_place" = 1 ] || ours "$root" || die "$root holds another program ($name). Choose another folder with --root."
        before=$(json value "$root/package.json" version)
    elif [ -d "$root" ] && [ -n "$(ls -A "$root")" ] && [ ! -f "$root/bin/nibbler" ]; then
        die "$root is not empty and holds no installation of this server. Choose another folder with --root."
    fi
    if [ ${#remove[@]} -gt 0 ]; then
        [ -n "$before" ] && [ "$in_place" = 0 ] || die "$root holds no installation of this server."
        say "Changing the installation of Nibbler $before in $root"
    elif [ "$same" = 1 ]; then say "Changing the installation of Nibbler $version in $root"
    elif [ -n "$before" ]; then say "Updating Nibbler $before to $version in $root"
    else say "Installing Nibbler $version in $root"; fi

    TEMP_DIR=$(mktemp -d)
    trap 'rm -rf -- "$TEMP_DIR"' EXIT
    local ask=0 more=0
    if [ "$unattended$dry" = 00 ] && { [ -t 0 ] || [ -n "${NIBBLER_ASK:-}" ]; }; then ask=1; fi   # NIBBLER_ASK: tests
    if [ "$((${#with[@]} + ${#without[@]} + port + auto + no_auto + verify))$default" != 0 ]; then more=1; fi
    # What was asked for and what is there, for models.py. Lists go over as lines, since names may hold anything else
    ROOT=$root SOURCE=$HERE PLATFORM=$plat ASK=$ask DRY=$dry VERIFY=$verify FORCE=$force CONVERT=$convert PORT=$port DEFAULT=$default \
        EARLIER=$earlier SAME=$same IN_PLACE=$in_place OLD_FORM=$old_form BEFORE=$before ADD=$add UPDATE=$update ASKS_MORE=$more MODELS=$(IFS=,; echo "${models[*]}") \
        WITH=$(IFS=,; echo "${with[*]}") WITHOUT=$(IFS=,; echo "${without[*]}") DIRS=$(printf '%s\n' "${dirs[@]}") \
        REMOVE=$(IFS=,; echo "${remove[*]}") REMOVE_MODELS=$remove_models json request "$TEMP_DIR"
    if [ ${#remove[@]} -gt 0 ]; then remove_kernels "$root" "$dry" "$force" "$start"; return; fi
    json plan "$TEMP_DIR/request.json"
    if [ "$dry" = 1 ]; then say; say 'This was a dry run: nothing was changed.'; return; fi
    [ "$(json value "$TEMP_DIR/plan.json" go)" = true ] || return 0

    # From here on things change. What a new model needs is downloaded while a server that runs goes on running
    local ran=0 kept f
    if [ -n "$before" ]; then json fetch "$TEMP_DIR/plan.json" new; fi
    if { [ "$same" = 0 ] || [ "$(json value "$TEMP_DIR/plan.json" kernels)" != '[]' ]; } && [ -n "$(own_server "$root")" ]; then
        stop_own "$root" "$force"
        ran=1
        say 'The server has stopped.'
    fi
    WAS_SERVICE=0
    if [ "$in_place" = 1 ]; then clear_earlier "$root"; elif [ "$old_form" = 1 ]; then save_earlier "$root"; fi
    if [ "$WAS_SERVICE$no_auto" = 10 ]; then auto=1; fi
    if [ "$same" = 0 ]; then
        mkdir -p "$root/bin/kernels"
        kept=$(json value "$TEMP_DIR/plan.json" kept)   # kernels that are newer in the installation
        while read -r _ f; do
            [ "$f" != package.json ] || continue   # last
            if [[ $f =~ ^bin/kernels/([^/]+)/ && $kept == *"\"${BASH_REMATCH[1]}\""* ]]; then continue; fi
            mkdir -p "$root/$(dirname "$f")"
            cp -- "$HERE/$f" "$root/$f.new"   # a new file, since a program that runs cannot be written into
            mv -f -- "$root/$f.new" "$root/$f"
        done < "$HERE/SHA256SUMS"
        cp -- "$HERE/package.json" "$root/package.json"
    fi
    json kernels "$TEMP_DIR/plan.json"
    mkdir -p "$root/models" "$root/logs"
    json fetch "$TEMP_DIR/plan.json" all
    if [ "$verify" = 1 ]; then json fetch "$TEMP_DIR/plan.json" used; fi
    json settings "$TEMP_DIR/plan.json"
    local count
    count=$(json value "$TEMP_DIR/plan.json" models)
    if [ "$count" != 0 ]; then test_settings "$root"; fi

    if [ "$auto" = 1 ] && [ "$count" != 0 ]; then
        command -v systemctl > /dev/null || die 'The server is installed, but --autostart needs systemd, which is not here.'
        write_unit "$root"
        systemctl --user daemon-reload
        systemctl --user enable --quiet nibbler.service
        if [ "$(loginctl show-user "$(id -un)" -p Linger --value 2> /dev/null)" != yes ]; then
            say 'The server starts when you log in. To have it start with the computer: sudo loginctl enable-linger '"$(id -un)"
        fi
    fi
    if [ "$no_auto" = 1 ] && our_unit "$root"; then
        systemctl --user disable --quiet nibbler.service
        rm -f -- "$UNIT"
        systemctl --user daemon-reload
    fi

    say
    say "Nibbler $version is installed in $root"
    if [ "$in_place" = 1 ]; then say "It has taken the place of ${before:+version }${before:-an earlier version}. The settings of that one are kept in $(json value "$RULES" inPlace settings)."
    elif [ "$old_form" = 1 ]; then say "The settings there were those of an earlier version. They are kept in $(json value "$RULES" inPlace settings)."; fi
    if [ "$(json value "$TEMP_DIR/plan.json" converted)" = true ]; then
        say 'The earlier installations in other folders are untouched. Stop their servers before this one starts; when all is well, remove them with their own uninstallers - but keep model files this server uses there.'
    fi
    if [ "$count" = 0 ]; then say 'No model is installed yet: run install.sh there to add one.'; return; fi
    if [ "$start$ran" = 00 ]; then say 'Start it with start-nibbler.sh there.'; return; fi
    if [ "$same$ran" = 10 ] && [ -n "$(own_server "$root")" ]; then say 'The server is running; it takes up changed settings when it starts again.'; return; fi
    "$root/start-nibbler.sh" || die 'The server is installed, but did not start.'
}

main "$@"; exit   # bash reads a script as it goes, and an update replaces this one
