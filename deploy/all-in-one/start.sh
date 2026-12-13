#!/bin/sh
# One image, three roles (DEPLOY_ROLE):
#   all     Postgres, Quarry's API and Duet in one container (the default)
#   quarry  Postgres and Quarry's API only, listening on the private network for a Duet service
#   duet    Duet only, using the Quarry at DUET_QUARRY_URL with DUET_QUARRY_TOKEN
# Split Quarry out when a call and a search compete for the CPU: on Railway, searches took
# 40-60 ms alone but a median 157 ms and up to 1.6 s while a call ran in the same container.
# State lives on the volume at /data: Postgres in /data/pg, Duet's agents and history in /data/duet.db.
set -e
ROLE="${DEPLOY_ROLE:-all}"
case "$ROLE" in all|quarry|duet) ;; *) echo "start: DEPLOY_ROLE must be all, quarry or duet" >&2; exit 1;; esac
random_token() { head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n'; }

start_quarry() {
  # host: 127.0.0.1 when Duet is in this container; "::" for Railway's (IPv6) private network
  host="$1"
  PG=/usr/lib/postgresql/17/bin
  PGDATA=/data/pg
  PSQL="psql -h 127.0.0.1 -U quarry -v ON_ERROR_STOP=1 -q"
  fresh=0
  if [ ! -s "$PGDATA/PG_VERSION" ]; then
    mkdir -p "$PGDATA" && chown postgres:postgres "$PGDATA"
    # trust auth is safe here: Postgres listens on 127.0.0.1 inside this container only
    su postgres -c "$PG/initdb -D $PGDATA -U quarry --auth=trust" >/dev/null
    fresh=1
  fi
  su postgres -c "$PG/pg_ctl -D $PGDATA -o '-c listen_addresses=127.0.0.1' -l /tmp/postgres.log -w start"
  if [ "$fresh" = 1 ]; then
    $PSQL -d postgres -c "CREATE DATABASE quarry"
    $PSQL -d quarry -c "CREATE EXTENSION IF NOT EXISTS vector"
  fi
  # Load the bundled snapshot whenever it differs from the one loaded last, replacing the old
  # data: knowledge bases change locally and ship in the bundle, so the same service and volume
  # are redeployed instead of a new pair each time. Nothing is uploaded here (no parse worker),
  # so the snapshot is the whole of Quarry's data.
  seed_sum=$(sha256sum /seed/quarry.sql | cut -d' ' -f1)
  if [ "$seed_sum" != "$(cat /data/seed.sha256 2>/dev/null)" ]; then
    $PSQL -d quarry -c "DROP SCHEMA IF EXISTS quarry CASCADE"
    $PSQL -d quarry -f /seed/quarry.sql
    echo "$seed_sum" > /data/seed.sha256
    echo "start: loaded the Quarry snapshot"
  fi
  export QUARRY_ANSWER_TOKEN="${QUARRY_ANSWER_TOKEN:-$(random_token)}"
  export QUARRY_DATABASE_URL="postgresql://quarry@127.0.0.1:5432/quarry" QUARRY_DB_SCHEMA=quarry \
         QUARRY_STORAGE_BACKEND=postgres QUARRY_ENV="${QUARRY_ENV:-demo}"
  cd /opt/quarry && venv/bin/python -m quarry.cli migrate >/dev/null
  OMP_NUM_THREADS="${QUARRY_THREADS:-4}" venv/bin/python -m uvicorn quarry.api.app:app \
    --host "$host" --port "${QUARRY_PORT:-8081}" --log-level warning &
  cd /
}

case "$ROLE" in
  quarry)
    # Reached from another service, so the token must be set (and shared with Duet as DUET_QUARRY_TOKEN).
    [ -n "$QUARRY_API_TOKENS" ] || { echo "start: set QUARRY_API_TOKENS" >&2; exit 1; }
    start_quarry "::"
    wait
    ;;
  all)
    # One token for this boot, shared by Quarry and Duet; Quarry is never reachable from outside.
    TOKEN=$(random_token)
    export QUARRY_API_TOKENS="$TOKEN" DUET_QUARRY_TOKEN="$TOKEN" DUET_QUARRY_URL=http://127.0.0.1:8081
    start_quarry 127.0.0.1
    ;;
esac

# Duet warms its knowledge bases at boot, so wait for Quarry to answer first.
i=0
until curl -fsS "${DUET_QUARRY_URL%/}/health" >/dev/null 2>&1; do
  i=$((i + 1)); [ "$i" -gt 300 ] && { echo "start: Quarry did not come up at $DUET_QUARRY_URL" >&2; exit 1; }
  sleep 1
done
echo "start: Quarry is up"
export DUET_PORT="${PORT:-8080}" OMP_NUM_THREADS="${DUET_THREADS:-2}"
exec /app/.venv/bin/python -m duet.server
