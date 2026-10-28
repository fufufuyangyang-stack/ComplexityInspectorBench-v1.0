#!/usr/bin/env bash
# Download the test sets and the results of ComplexityInspector(Bench) v1.0 from Hugging Face
# (ComplexityInspector-test-dataset/ComplexityInspector-v1.0-dataset, tag v1.0) into data/, where the run
# and analysis scripts expect them.
#
# Usage:
#   bash download_data.sh [<path in the dataset> ...]
#
#   no argument   everything: data/round_1/, data/round_2/, data/round_3/ (the test sets) and
#                 data/results/ (the results of the runs), about 1.1 GB
#   <path> ...    only the files under these paths, e.g. round_2, or round_2 results/round_2
#
# Examples:
#   bash download_data.sh                            # everything
#   bash download_data.sh round_2                    # the test sets the run scripts read
#   bash download_data.sh round_2 results/round_2    # and the results scored on them
#
# Needs curl and python3 (standard library only); no Hugging Face account. Every file is checked
# against the hash Hugging Face lists for it, and a file already present with the right content is
# skipped, so running the script again resumes an interrupted download.

set -eo pipefail

REPO=ComplexityInspector-test-dataset/ComplexityInspector-v1.0-dataset
REVISION=v1.0

die() { echo "Error: $*" >&2; exit 1; }

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
    sed -n '2,/^$/s/^# \{0,1\}//p' "$0"
    exit 0
fi
command -v curl > /dev/null || die "curl not found"
command -v python3 > /dev/null || die "python3 not found"

# Run from the project root, so the script can be called from anywhere.
cd "$(dirname "$0")"

python3 - "$REPO" "$REVISION" "$@" << 'EOF'
import hashlib
import json
import os
import subprocess
import sys
import urllib.request

repo, revision, prefixes = sys.argv[1], sys.argv[2], [p.strip("/") for p in sys.argv[3:]]

with urllib.request.urlopen(f"https://huggingface.co/api/datasets/{repo}/tree/{revision}?recursive=true") as response:
    files = [entry for entry in json.load(response) if entry["type"] == "file" and entry["path"] != ".gitattributes"]
if prefixes:
    files = [f for f in files if any(f["path"] == p or f["path"].startswith(p + "/") for p in prefixes)]
    if not files:
        sys.exit(f"Error: no file of the dataset under {' '.join(prefixes)}")


def is_complete(path, entry):
    """Whether path holds the file entry describes: the same size and hash (SHA-256 for large files, the git blob hash otherwise)."""
    if not os.path.isfile(path) or os.path.getsize(path) != entry["size"]:
        return False
    with open(path, "rb") as f:
        content = f.read()
    if entry.get("lfs"):
        return hashlib.sha256(content).hexdigest() == entry["lfs"]["oid"]
    return hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest() == entry["oid"]


done = skipped = 0
for i, entry in enumerate(files, 1):
    path = os.path.join("data", entry["path"])
    if is_complete(path, entry):
        skipped += 1
        continue
    print(f"[{i}/{len(files)}] {path} ({entry['size'] / 1e6:.1f} MB)", flush=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{entry['path']}"
    subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", path + ".part", url], check=True)
    os.replace(path + ".part", path)
    if not is_complete(path, entry):
        sys.exit(f"Error: {path} does not match the dataset; run the script again")
    done += 1

print(f"{done} files downloaded, {skipped} already present, into data/ ({repo}, {revision})")
EOF
