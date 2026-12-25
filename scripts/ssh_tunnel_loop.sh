#!/usr/bin/env bash
# Keep an SSH reverse tunnel alive:
#   remote 127.0.0.1:$LPORT -> local 127.0.0.1:$LPORT  (local f2pool_relay.py)
# Usage: HOST=IP PORT=port KEY=~/.ssh/id_ed25519 LPORT=14420 ./ssh_tunnel_loop.sh
set -u
HOST="${HOST:?}"; PORT="${PORT:?}"; KEY="${KEY:-$HOME/.ssh/id_ed25519}"; LPORT="${LPORT:-14420}"
while true; do
  ssh -N -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
      -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 \
      -o ExitOnForwardFailure=yes \
      -i "$KEY" -p "$PORT" -R "127.0.0.1:${LPORT}:127.0.0.1:${LPORT}" "root@${HOST}" \
      >/dev/null 2>&1
  sleep 1
done
