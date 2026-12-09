#!/usr/bin/env bash
# Resumable parallel-range download into the global HF cache, for files the hub client cannot finish.
#
#   ./pget.sh <repo> <file> <sha256> <size-bytes>
#
# Why: huggingface_hub 2.5.0 restarts a file from 0 after any failure
# (`_download_to_tmp_and_move()` opens "wb", unique temp name, deletes on failure, PR #4228), and this
# network drops a 40 GiB response after ~1 MiB. One connection gives 0.5-1 MB/s; eight ranges on the
# same file measure 5.5-9 MB/s.
#
# The bytes land where the client would put them:
#   ~/.cache/huggingface/hub/models--<org>--<name>/blobs/<sha256>.incomplete -> blobs/<sha256>
# plus the snapshot symlink and refs/main, so `hf` and the engines see a normal cached file.
# One 1 GiB range per worker, a marker per finished range, so a re-run redoes only the unfinished ones.
set -uo pipefail
REPO=${1:?repo, e.g. WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-v3}
FILE=${2:?file inside the repo}
SHA=${3:?sha256 of the file}
SIZE=${4:?size in bytes}
PAR=${PAR:-20}
CHUNK=${CHUNK:-$((1024*1024*1024))}
H="$HOME/.cache/huggingface/hub/models--${REPO%%/*}--${REPO#*/}"
URL="https://hf-mirror.com/$REPO/resolve/main/$FILE"
BLOB="$H/blobs/$SHA"
PART="$BLOB.incomplete"
MARK="$H/.chunks-$SHA"
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY

mkdir -p "$H/blobs" "$MARK"
if [ -e "$BLOB" ] && [ "$(stat -c %s "$BLOB")" = "$SIZE" ]; then echo "ALREADY $(stat -c %s "$BLOB")"; exit 0; fi
for f in "$BLOB".*.incomplete; do
  [ -e "$f" ] || continue
  if [ ! -e "$PART" ] || [ "$(stat -c %s "$f")" -gt "$(stat -c %s "$PART")" ]; then mv -f "$f" "$PART"; else rm -f "$f"; fi
done
[ -e "$PART" ] || truncate -s 0 "$PART"
[ "$(stat -c %s "$PART")" -lt "$SIZE" ] && truncate -s "$SIZE" "$PART"

chunk() {
  local i=$1 start=$2 end=$3 tmp="$H/blobs/.part$1" want
  [ -e "$MARK/$i.done" ] && return 0
  [ "$end" -ge "$SIZE" ] && end=$(( SIZE - 1 ))
  want=$(( end - start + 1 ))
  for try in $(seq 1 40); do
    curl -sS -L --connect-timeout 20 --max-time 1800 -r "$start-$end" -o "$tmp" "$URL" || true
    if [ "$(stat -c %s "$tmp" 2>/dev/null || echo 0)" = "$want" ]; then
      dd if="$tmp" of="$PART" bs=1048576 seek=$(( start / 1048576 )) conv=notrunc status=none
      rm -f "$tmp"; touch "$MARK/$i.done"; return 0
    fi
    sleep 4
  done
  echo "range $i failed"; return 1
}
export -f chunk; export H URL PART MARK SIZE CHUNK

ranges=(); i=0
for (( off=0; off<SIZE; off+=CHUNK )); do ranges+=("$i $off $(( off + CHUNK - 1 ))"); i=$(( i + 1 )); done
echo "ranges ${#ranges[@]}, prefix $(stat -c %s "$PART")"
printf '%s\n' "${ranges[@]}" | xargs -P "$PAR" -n 3 bash -c 'chunk "$@"' _ || { echo INCOMPLETE; exit 2; }
echo "verifying sha256"
if echo "$SHA  $PART" | sha256sum -c -; then
  mv -f "$PART" "$BLOB"
  COMMIT=${COMMIT:-main}
  mkdir -p "$H/snapshots/$COMMIT"
  ln -sfn "../../blobs/$SHA" "$H/snapshots/$COMMIT/$FILE"
  echo "$COMMIT" > "$H/refs/main"
  rm -rf "$MARK" "$H/blobs/$SHA".*.incomplete
  echo "OK $BLOB $(stat -c %s "$BLOB")"
else
  echo "SHA_MISMATCH kept as $PART"; exit 3
fi
