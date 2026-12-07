#!/usr/bin/env bash
# Sync helper between the Mac and SCRTP.
#   ./sync.sh push           push code to GitHub and pull it on SCRTP
#   ./sync.sh pull-derived   rsync small derived results SCRTP -> 04_Data/Derived
#   ./sync.sh pull-outputs   rsync figures/tables/models SCRTP -> 06_Outputs
# Configure the host alias in ~/.ssh/config and the paths below.
set -euo pipefail

SCRTP_HOST="${SCRTP_HOST:-scrtp}"                         # ssh alias
REMOTE_REPO="${REMOTE_REPO:-/storage/politics/poukfr/dissertation}"  # repo clone on SCRTP
REMOTE_DERIVED="${REMOTE_DERIVED:-/storage/politics/poukfr/diss_data/derived}"
LOCAL_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
MAX="200m"   # safety: refuse to pull anything bigger (keeps embeddings off the laptop)

case "${1:-}" in
  push)
    git -C "$LOCAL_ROOT" push
    ssh "$SCRTP_HOST" "cd '$REMOTE_REPO' && git pull --ff-only"
    ;;
  pull-derived)
    rsync -avz --progress --max-size="$MAX" "$SCRTP_HOST:$REMOTE_DERIVED/" "$LOCAL_ROOT/04_Data/Derived/"
    ;;
  pull-outputs)
    rsync -avz --progress --max-size="$MAX" "$SCRTP_HOST:$REMOTE_REPO/06_Outputs/" "$LOCAL_ROOT/06_Outputs/"
    ;;
  *)
    sed -n '2,6p' "$0"; exit 1 ;;
esac
