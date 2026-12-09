#!/usr/bin/env bash
# Download the Basalt pack into the global HF cache, in parallel ranges.
#
# Why not plain `hf download`: this hub version (2.5.0) restarts a file from 0 on every
# attempt (`_download_to_tmp_and_move()` opens "wb", unique temp name, deletes on failure),
# and one connection to the mirror gives 0.5-1 MB/s here, so 32 GiB never finishes. Eight
# ranges on the same file measure 5.5-9 MB/s. The bytes still land where hf would put them:
#   ~/.cache/huggingface/hub/models--jesdga--Qwen4-35B-A3B-Basalt/blobs/<sha256>.incomplete
# renamed to blobs/<sha256> + snapshot symlink once sha256 checks out. No second copy.
#
# Each worker fetches one 1 GiB range into a temp file next to the blob and writes it in with
# dd; the marker is written only when the range is complete, so a re-run redoes just the
# unfinished ranges (at most 8 x 1 GiB).
#
#   ./download.sh
set -uo pipefail
H=$HOME/.cache/huggingface/hub/models--jesdga--Qwen4-35B-A3B-Basalt
S=82d6bdee6ec49ecf56ba38c55265d698d0954070ca8089c368820c14bfdd9371
F=Qwen4-35B-A3B-NVFP4.basalt
T=34384266513
COMMIT=8d5b27684bcfd9c4950f443ac727a8802716aa4d
URL="https://hf-mirror.com/jesdga/Qwen4-35B-A3B-Basalt/resolve/main/$F"
BLOB=$H/blobs/$S
PART=$BLOB.incomplete
MARK=$H/.chunks
CHUNK=$((1024*1024*1024))
PAR=20
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY

mkdir -p "$H/blobs" "$MARK"
if [ -e "$BLOB" ]; then echo "$S  $BLOB" | sha256sum -c - && echo ALREADY_OK; exit 0; fi
# fold any "<sha>.<uuid>.incomplete" left by an interrupted `hf download` into the part file
for f in "$BLOB".*.incomplete; do
  [ -e "$f" ] || continue
  if [ ! -e "$PART" ] || [ "$(stat -c %s "$f")" -gt "$(stat -c %s "$PART")" ]; then
    mv -f "$f" "$PART"; else rm -f "$f"; fi
done
have=$(stat -c %s "$PART" 2>/dev/null || echo 0)
[ "$have" -lt "$T" ] && truncate -s "$T" "$PART"

chunk() {
  local i=$1 start=$2 end=$3 tmp="$H/blobs/.part$1"
  local want
  [ -e "$MARK/$i.done" ] && return 0
  [ "$end" -ge "$T" ] && end=$(( T - 1 ))
  want=$(( end - start + 1 ))
  for try in $(seq 1 30); do
    curl -sS -L --connect-timeout 20 --max-time 1800 -r "$start-$end" -o "$tmp" "$URL"
    if [ "$(stat -c %s "$tmp" 2>/dev/null || echo 0)" = "$want" ]; then
      dd if="$tmp" of="$PART" bs=1048576 seek=$(( start / 1048576 )) conv=notrunc status=none
      rm -f "$tmp"; touch "$MARK/$i.done"; return 0
    fi
    sleep 4
  done
  return 1
}
export -f chunk; export H URL PART MARK T CHUNK

i=0; ranges=()
for (( off=0; off<T; off+=CHUNK )); do
  ranges+=("$i $off $(( off + CHUNK - 1 ))")
  i=$(( i + 1 ))
done
echo "ranges: ${#ranges[@]}  prefix: $have"
printf '%s\n' "${ranges[@]}" | xargs -P "$PAR" -n 3 bash -c 'chunk "$@"' _ || { echo INCOMPLETE; exit 2; }

echo "verifying sha256"
if echo "$S  $PART" | sha256sum -c -; then
  mv -f "$PART" "$BLOB"
  mkdir -p "$H/snapshots/$COMMIT"
  ln -sfn "../../blobs/$S" "$H/snapshots/$COMMIT/$F"
  echo "$COMMIT" > "$H/refs/main"
  rm -rf "$MARK" "$H/blobs/$S".*.incomplete
  echo "OK $BLOB $(stat -c %s "$BLOB")"
else
  echo "SHA_MISMATCH kept as $PART"; exit 3
fi
