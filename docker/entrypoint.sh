#!/usr/bin/env bash
# The container's start: the model (a catalog key, see `./zero-launcher.sh --list`, or a path to a .gguf in a mounted
# folder) downloaded into the Hugging Face cache if it is a key and not there yet, then served on all interfaces.
#   MODEL       catalog key or .gguf path (default 4b)
#   PORT        the server's port inside the container (default 8090)
#   GPUS        GPUs to split the model over (default 1)
#   MODE        fast, balanced or precise: speed against accuracy on Qwen4 and Flash Next (default: the model's own)
#   SERVER_ARGS more serverz options, e.g. "--ctx 32768"
#   OPTIONS     the speed and accuracy options (docs/options.md; `./zero-launcher.sh --options` lists them), a comma or
#               space list: an id turns one on ("copy_draft"), id=off turns it off ("xcpu=off"), id=value gives one its
#               value ("budget=12"). Exactly these, from the defaults, at every start: none saved in the data volume
set -eu
cd /opt/inferzero
./zero-launcher.sh --check || true
opts=()
[ -z "${MODE:-}" ] || opts+=(--mode "$MODE")
OPTIONS=${OPTIONS:-}
for o in ${OPTIONS//,/ }; do
  case "$o" in
    *=off) opts+=(--no-opt "${o%=off}");;
    *=default) opts+=(--default-opt "${o%=default}");;
    *) opts+=(--opt "$o");;
  esac
done
# (--host 0.0.0.0: reachable through the published port; compose.yaml publishes it on 127.0.0.1 only, since the
#  server has no password of its own. --yes: the download without a question.)
# (not exec: after a GPU hang or a lost GPU (exit 3 or 4, docs/gpu-failsafe.md) the container stays up, idle, instead
#  of being restarted onto the hung GPU by compose's restart policy; the signals are passed on to the launcher)
# shellcheck disable=SC2086
./zero-launcher.sh --model "${MODEL:-4b}" --host 0.0.0.0 --port "${PORT:-8090}" --gpus "${GPUS:-1}" \
  --no-browser --yes --no-saved-options ${opts[@]+"${opts[@]}"} -- ${SERVER_ARGS:-} &
pid=$!
trap 'kill -TERM $pid 2>/dev/null' INT TERM
rc=0
wait "$pid" || rc=$?
if kill -0 "$pid" 2>/dev/null; then rc=0; wait "$pid" || rc=$?; fi  # (a signal ended the first wait)
trap - INT TERM
if [ "$rc" = 3 ] || [ "$rc" = 4 ]; then
  # (the server's marker tells a hung or lost GPU from the launcher's own 4, the port in use)
  if [ -f "${ARC_DATA_DIR:-$HOME/.inferzero}/gpu_hang.txt" ]; then
    echo "inferzero: the GPU hung or was lost (exit $rc): restart the host before using the GPU again; the container waits" >&2
  else
    echo "inferzero: stopped (exit $rc, the reason is above); the container waits instead of starting again" >&2
  fi
  trap 'exit 0' INT TERM
  while :; do sleep 3600 & wait $! || true; done
fi
exit "$rc"
