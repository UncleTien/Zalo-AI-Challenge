#!/bin/sh
set -eu

IMAGE="${1:?usage: check_docker_reproducibility.sh IMAGE DATA_ROOT OUTPUT_DIR}"
DATA_ROOT="${2:?usage: check_docker_reproducibility.sh IMAGE DATA_ROOT OUTPUT_DIR}"
OUTPUT_DIR="${3:?usage: check_docker_reproducibility.sh IMAGE DATA_ROOT OUTPUT_DIR}"
mkdir -p "$OUTPUT_DIR"

for run in 1 2 3; do
  docker run --rm --network none -v "$DATA_ROOT:/data:ro" -v "$OUTPUT_DIR:/out" \
    -e OUTPUT_PATH="/out/submission_${run}.jsonl" \
    -e REPORT_PATH="/out/report_${run}.json" "$IMAGE"
done

sha256sum "$OUTPUT_DIR"/submission_*.jsonl
cmp "$OUTPUT_DIR/submission_1.jsonl" "$OUTPUT_DIR/submission_2.jsonl"
cmp "$OUTPUT_DIR/submission_1.jsonl" "$OUTPUT_DIR/submission_3.jsonl"
