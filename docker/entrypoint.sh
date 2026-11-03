#!/bin/sh
set -eu

DATA_ROOT="${DATA_ROOT:-/data}"
OUTPUT_PATH="${OUTPUT_PATH:-/app/result/submission.jsonl}"
REPORT_PATH="${REPORT_PATH:-/app/result/public_test_report.json}"
DEVICE="${DEVICE:-cpu}"
DTYPE="${DTYPE:-float32}"

if [ ! -f "$DATA_ROOT/public_test/public_test.jsonl" ]; then
  echo "ERROR: dataset is missing: $DATA_ROOT/public_test/public_test.jsonl" >&2
  exit 2
fi

exec python /app/scripts/run_public_test.py \
  --root /app \
  --dataset-root "$DATA_ROOT" \
  --output "$OUTPUT_PATH" \
  --report "$REPORT_PATH" \
  --device "$DEVICE" \
  --dtype "$DTYPE"
