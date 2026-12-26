#!/bin/bash
# fetch_flux_curl.sh — resume-download remaining FLUX.2 Klein base-9B shards with curl (Range resume), fallback to hf_transfer.
F="${MIKU_CHECKPOINT_DIR:-$HOME/models/MIKU-checkpoints}/flux2-klein-base-9b"
B="https://huggingface.co/Runware/BFL-FLUX.2-klein-base-9B/resolve/main"
LOG=$F/curl_download.log
mkdir -p "$F"
cd "$F" || exit 1
echo "START $(date -Is)" >> "$LOG"
fetch() { # rel expected_bytes
  local rel="$1" expected="$2"
  local dst="$F/$rel"
  mkdir -p "$(dirname "$dst")"
  if [ -f "$dst" ] && [ "$(stat -c %s "$dst")" = "$expected" ]; then echo "skip $rel $(stat -c %s "$dst")" >> "$LOG"; return 0; fi
  local have=0
  if [ -f "$dst.part" ]; then have=$(stat -c %s "$dst.part"); fi
  if [ "$have" -gt "$expected" ]; then rm -f "$dst.part"; have=0; fi
  for attempt in 1 2 3 4 5 6; do
    echo "attempt $attempt $rel have=$have $(date -Is)" >> "$LOG"
    curl -sS -L -C - --retry 3 --retry-delay 2 --connect-timeout 30 --speed-limit 200000 --speed-time 30 -o "$dst.part" "$B/$rel" >> "$LOG" 2>&1
    local rc=$?
    have=$(stat -c %s "$dst.part" 2>/dev/null || echo 0)
    echo "  rc=$rc size=$have/$expected $(date -Is)" >> "$LOG"
    if [ "$have" = "$expected" ]; then mv -f "$dst.part" "$dst"; echo "DONE $rel $have $(date -Is)" >> "$LOG"; return 0; fi
    sleep 3
  done
  echo "FAILED $rel size=$have expected=$expected" >> "$LOG"; return 1
}
# order: smaller first to enable quick testing
fetch text_encoder/model-00001-of-00004.safetensors 4902257696
fetch text_encoder/model-00002-of-00004.safetensors 4915960368
fetch text_encoder/model-00003-of-00004.safetensors 4983068496
fetch transformer/diffusion_pytorch_model-00002-of-00002.safetensors 8356121608
fetch transformer/diffusion_pytorch_model-00001-of-00002.safetensors 9801069272
echo "ALL_FETCH_DONE $(date -Is)" >> "$LOG"
