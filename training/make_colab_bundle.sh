#!/usr/bin/env bash
# Packs the Daedalus source the Colab notebook needs (harness crates, specs, targets,
# blueprints, training scripts, curriculum) into one small zip. Build output, dependencies,
# your projects, and previous training output are left out.
#
# Usage: ./training/make_colab_bundle.sh
# Then upload training/out/daedalus-colab-bundle.zip to Google Drive under MyDrive/daedalus/.

set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

OUT="training/out/daedalus-colab-bundle.zip"
TMP="training/out/.daedalus-colab-bundle.$$.zip"
mkdir -p training/out

# Tracked files plus new untracked ones, so uncommitted work is included.
git ls-files -co --exclude-standard \
  | grep -v -E '^(ui/|src-tauri/|target/|\.workspaces/|training/out/)' \
  | zip -q "$TMP" -@

mv -f "$TMP" "$OUT"
echo "Wrote $OUT ($(du -h "$OUT" | cut -f1), $(unzip -l "$OUT" | tail -1 | awk '{print $2}') files)"
