#!/usr/bin/env bash
# Usage: scripts/download_data.sh ade | goose
set -euo pipefail
cd "$(dirname "$0")/.."; mkdir -p data; cd data
get() {  # url, size in GB, licence
  echo; echo "URL:     $1"; echo "Size:    about $2 GB (plus the same again to extract)"; echo "Licence: $3"
  echo "Free:    $(df -h . | awk 'NR==2{print $4}')"
  read -rp "Download? [y/N] " ok; [[ $ok == y ]] || return 1
  curl -L --fail --retry 5 -C - -O "$1"; unzip -tq "$(basename "$1")"
}
case "${1:-}" in
  ade) get http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip 1 \
         "non-commercial research and education only (images)" && unzip -qn ADEChallengeData2016.zip ;;
  goose) for f in gooseEx_2d_train:15 gooseEx_2d_val:1.4; do
           get "https://goose-dataset.de/storage/${f%%:*}.zip" "${f##*:}" "CC BY-SA 4.0" && unzip -qn "${f%%:*}.zip" -d "${f%%:*}"
         done ;;
  *) echo "usage: $0 ade|goose"; exit 1 ;;
esac
