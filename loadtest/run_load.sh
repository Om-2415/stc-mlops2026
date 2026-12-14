#!/usr/bin/env bash
# Run the Locust test at 10, 50 and 100 concurrent users, DURATION each (default 2m),
# then print the results table. The API must already be running on HOST.
set -euo pipefail
HOST="${HOST:-http://localhost:8000}"
DURATION="${DURATION:-2m}"
cd "$(dirname "$0")/.."
mkdir -p loadtest/results
for u in 10 50 100; do
  echo "=== $u users for $DURATION against $HOST ==="
  locust -f loadtest/locustfile.py --host "$HOST" --headless -u "$u" -r "$u" -t "$DURATION" \
    --csv "loadtest/results/u$u" --html "loadtest/results/u$u.html" --only-summary
done
python scripts/load_table.py
