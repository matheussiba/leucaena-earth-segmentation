#!/usr/bin/env bash
# Monta o disco O: (ALS_IGC) em /mnt/o no WSL para permitir sincronizacao automatica
# sob demanda no Linux/WSL (ver pipeline/sync_als_igc.py e ALS_IGC_ROOT no .env).
# Uso:  bash scripts/wsl-mount-als.sh
set -euo pipefail

MNT=/mnt/o
if mountpoint -q "$MNT" 2>/dev/null; then
  echo "Already mounted: $MNT"
else
  sudo mkdir -p "$MNT"
  sudo mount -t drvfs 'O:' "$MNT"
  echo "Mounted O: at $MNT"
fi

if [ -d "$MNT/ALS_IGC" ]; then
  echo "OK: $MNT/ALS_IGC acessivel."
else
  echo "[WARN] $MNT montado, mas $MNT/ALS_IGC nao encontrado."
fi
