#!/usr/bin/env bash
# Start the MASTER OCR sidecar (activate the mmocr1 venv first, see README.md)
cd "$(dirname "$0")"
export MASTER_CFG="${MASTER_CFG:-$HOME/Projects/mmocr-repo/configs/textrecog/master/master_resnet31_12e_st_mj_sa.py}"
export MASTER_CKPT="${MASTER_CKPT:-$HOME/Projects/mmocr-poc/weights/master_zoo.pth}"
exec python -m uvicorn server:app --host 127.0.0.1 --port "${MASTER_PORT:-8899}"
