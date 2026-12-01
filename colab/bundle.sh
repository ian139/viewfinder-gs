#!/usr/bin/env bash
# Pack the current working tree (tracked + modified files, colab/, checkpoints)
# into a tarball for upload to a Colab VM. Prints the tarball path.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${1:-${TMPDIR:-/tmp}/vf_bundle.tgz}"
{ git ls-files; git ls-files --others --exclude-standard; ls outputs/models/*.pt 2>/dev/null; } \
  | sort -u | while read -r f; do [ -f "$f" ] && echo "$f"; done > "${OUT}.list"
COPYFILE_DISABLE=1 tar --no-xattrs -czf "$OUT" -T "${OUT}.list" 2>/dev/null || COPYFILE_DISABLE=1 tar -czf "$OUT" -T "${OUT}.list"
rm -f "${OUT}.list"
echo "$OUT"
