#!/bin/sh
# Assemble the build context for deploy/all-in-one/Dockerfile in $1 (a fresh directory), then
# deploy it with `railway up` from there. Needs: this repo's models/ (gitignored), a Quarry
# checkout at $QUARRY_SRC, and the local Quarry Postgres container $QUARRY_PG for the snapshot.
set -e
OUT=${1:?usage: bundle.sh <empty output dir>}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
QUARRY_SRC=${QUARRY_SRC:-$HOME/Documents/quarry-advanced-retrieval}
QUARRY_PG=${QUARRY_PG:-quarry-e2e-pg}

mkdir -p "$OUT/app/models" "$OUT/quarry" "$OUT/seed"
cd "$REPO"
git ls-files -co --exclude-standard duet web scenarios profiles pyproject.toml uv.lock | rsync -a --files-from=- . "$OUT/app/"
rsync -a models/gate-v4 models/relevance models/rewriter-duet-v5f models/fast_t5.py models/kbtrigger.py "$OUT/app/models/"
cp deploy/all-in-one/Dockerfile deploy/all-in-one/start.sh "$OUT/"
cd "$QUARRY_SRC"
git ls-files quarry migrations requirements.txt | rsync -a --files-from=- . "$OUT/quarry/"
docker exec "$QUARRY_PG" pg_dump -U quarry -d quarry -n quarry --no-owner --no-privileges > "$OUT/seed/quarry.sql"
find "$OUT" -name __pycache__ -prune -exec rm -rf {} +
du -sh "$OUT"
