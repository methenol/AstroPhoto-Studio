#!/bin/sh
# Starts as root, makes the output volume writable for the user the server runs as, then drops
# to that user (the images volume stays read-only and is never touched).
#
# The user: PUID / PGID when set, otherwise the owner of the mounted output folder (so files
# keep belonging to whoever owns it on the host), or 1000:1000 when that is root (a folder
# Docker created because it did not exist).
set -e
OUT=/data/output
# PUID usually has no /etc/passwd entry in the image: name the user through the environment, as
# getpass.getuser() (PyTorch's compile cache, among others) otherwise fails with
# "getpwuid(): uid not found"
export USER="${USER:-astrophoto}" LOGNAME="${LOGNAME:-astrophoto}"
# Siril keeps every frame of a sequence open (2000+ subs): raise the open-files limit as far as allowed
ulimit -n 1048576 2>/dev/null || ulimit -n "$(ulimit -Hn)" 2>/dev/null || true

# per-user directories of the tools (HOME is on the output volume): Siril, GraXpert, RC-Astro, StarNet.
# siril-scripts / siril-spcc-database must sit at their XDG location (canonical clones from the image).  A copy that is
# not the image's (its .image-version: upstream commit + the patches) is replaced: copied once and never again, the
# volume kept the 2026-10-14 scripts through every rebuild, and patched scripts never reached Siril.  One definition,
# run by both start paths (the user's own and root dropping to the user).
PREPARE_HOME='
    mkdir -p "$HOME/.config" "$HOME/.local/share" "$HOME/tools"
    for d in /opt/siril-data/*; do
        [ -d "$d" ] || continue
        t="$HOME/.local/share/$(basename "$d")"
        if [ ! -e "$t" ] || [ "$(cat "$d/.image-version" 2>/dev/null)" != "$(cat "$t/.image-version" 2>/dev/null)" ]; then
            rm -rf "$t.new" && cp -a "$d" "$t.new" && rm -rf "$t" && mv "$t.new" "$t"
        fi
    done'
prepare_home() { sh -c "$PREPARE_HOME"; }

# one line per tool in the container log (read-only queries), run AS THE USER THE SERVER RUNS AS: the tools keep per-user
# state in $HOME, and RC-Astro rewrites its licence file on ordinary use.  Run as root, the CLI computed root's machine
# identity (root can read /sys/class/dmi/id/product_uuid), rewrote .home/.config/RC-Astro/rc-astro.cfg as a root-owned
# file and deactivated the licence at every container start (2026-11-27 rebuild, 2026-11-28 reboot, 2026-11-29 redeploy).
REPORT_TOOLS='
    echo "[tools] siril:    $(siril-cli -v 2>/dev/null | tail -n 1 || echo missing)"
    echo "[tools] graxpert: $(/opt/graxpert/bin/python /opt/graxpert/gx_run.py -v 2>/dev/null | tail -n 1 || echo missing)"
    if [ -x "$STARNET_DIR/starnet2" ]; then
        echo "[tools] starnet2: $("$STARNET_DIR/starnet2" --version 2>&1 | grep -v "^$" | head -n 1)"
    else
        echo "[tools] starnet2: not installed (download in the Tools panel)"
    fi
    if [ -x "$RCASTRO_BIN" ]; then
        echo "[tools] rc-astro: schemaVersion $(LD_LIBRARY_PATH="$TOOL_LD_LIBRARY_PATH" "$RCASTRO_BIN" --json --no-banner 2>/dev/null \
            | python -c "import json,sys; print(json.load(sys.stdin).get(\"schemaVersion\"))" 2>/dev/null || echo "?")"
    else
        echo "[tools] rc-astro: installer not provided (vendor/ at build time)"
    fi'
report_tools() { sh -c "$REPORT_TOOLS"; }

if [ "$(id -u)" != "0" ]; then
    prepare_home 2>/dev/null || true
    report_tools
    exec "$@"                       # started with --user: nothing to fix, run as given
fi

mkdir -p "$OUT"
owner_uid=$(stat -c %u "$OUT")
owner_gid=$(stat -c %g "$OUT")
if [ -z "$PUID" ]; then
    if [ "$owner_uid" != "0" ]; then PUID=$owner_uid; else PUID=1000; fi
fi
if [ -z "$PGID" ]; then
    if [ "$owner_uid" != "0" ]; then PGID=$owner_gid; else PGID=1000; fi
fi

if [ "$PUID" = "0" ]; then
    mkdir -p "$HOME"
    prepare_home
    report_tools
    exec "$@"
fi

as_user() { setpriv --reuid="$PUID" --regid="$PGID" --clear-groups "$@"; }

# only what does not belong to the user yet: a no-op after the first start
if [ "$owner_uid" != "$PUID" ] || [ "$owner_gid" != "$PGID" ]; then
    chown "$PUID:$PGID" "$OUT" 2>/dev/null || true
fi
find "$OUT" \( ! -user "$PUID" -o ! -group "$PGID" \) -exec chown -h "$PUID:$PGID" {} + 2>/dev/null || true

if ! as_user sh -c "test -w '$OUT' && mkdir -p '$HOME'"; then
    echo "ERROR: the output folder (OUTPUT_DIR, mounted at $OUT) is not writable by $PUID:$PGID" >&2
    echo "       and its ownership could not be changed (owner $(stat -c %u:%g "$OUT"), mode $(stat -c %a "$OUT"))." >&2
    echo "       On a NAS share that squashes root, set PUID / PGID in .env to the share's owner," >&2
    echo "       or make the folder writable for $PUID:$PGID on the host." >&2
    exit 1
fi

# prepare the tool directories and report the tools as the user (so everything is owned by it, and RC-Astro sees the
# same computer as the server's own runs), then start
as_user sh -c "$PREPARE_HOME" || true
as_user sh -c "$REPORT_TOOLS" || true
exec setpriv --reuid="$PUID" --regid="$PGID" --clear-groups "$@"
