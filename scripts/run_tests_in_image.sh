#!/bin/sh
# run_tests_in_image.sh - run the test files inside the processor image, in a
# throwaway container that does NOT mount the data dir.
#
# Never run the tests with `docker compose exec processor`: that container has
# BASE_DIR=/data, the live database, media and models, and a test that cleans
# up after itself in the wrong place deletes all of it (FLEET-709).
#
# Here the CUDA and host-library mounts match docker-compose.yaml so torch
# loads, BASE_DIR points into the container's own disposable layer, and the
# real model weights are mounted read-only so nothing can delete them.
#
# Run on the Jetson, from the checkout:
#   ./scripts/run_tests_in_image.sh                         # every tests/test_*.py
#   ./scripts/run_tests_in_image.sh tests/test_alpr.py      # just these
#
# Env:
#   IMAGE        image to test (default: tesla-alerts-processor)
#   MODELS_HOST  weights to mount read-only (default: /mnt/jetsondata/tesla-alerts/models)
#   TESTS_DIR    run this tests/ directory (mounted read-only over the image's
#                /app/tests) instead of the one baked into the image

set -u

image="${IMAGE:-tesla-alerts-processor}"
models="${MODELS_HOST:-/mnt/jetsondata/tesla-alerts/models}"
repo="$(cd "$(dirname "$0")/.." && pwd)"
tests_dir="${TESTS_DIR:-$repo/tests}"

if [ "$#" -eq 0 ]; then
  set -- $(cd "$tests_dir/.." && ls tests/test_*.py)
fi

tests_mount=""
[ -n "${TESTS_DIR:-}" ] && tests_mount="-v $TESTS_DIR:/app/tests:ro"

model_mount=""
[ -d "$models" ] && model_mount="-v $models:/models:ro -e MODELS_DIR=/models"

# shellcheck disable=SC2086
exec docker run --rm --runtime nvidia \
  -v /usr/local/cuda-12.6:/usr/local/cuda:ro \
  -v /usr/lib/aarch64-linux-gnu:/host-lib:ro \
  $model_mount $tests_mount \
  -e PYTHONPATH=/app -e BASE_DIR=/scratch/data -e TZ=America/Los_Angeles \
  "$image" sh -c '
    mkdir -p /scratch/data
    failed=0
    for test in "$@"; do
      echo "== $test"
      python -u "/app/$test" || failed=$((failed + 1))
    done
    echo
    echo "$failed of $# test file(s) failed"
    [ "$failed" -eq 0 ]
  ' sh "$@"
