#!/usr/bin/env bash
set -u
HOST="${HOST:?}"; PORT="${PORT:?}"; KEY="${KEY:-$HOME/.ssh/id_ed25519}"; LPORT="${LPORT:-14420}"
TARGET="${TARGET:-aleo.f2pool.com:4420}"
while true; do
  ssh -N -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
      -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 \
      -o ExitOnForwardFailure=yes \
      -i "$KEY" -p "$PORT" -R "127.0.0.1:${LPORT}:${TARGET}" "root@${HOST}" \
      >/dev/null 2>&1
  sleep 1
done
