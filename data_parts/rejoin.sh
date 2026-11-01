#!/usr/bin/env bash
# Rebuild data/{train,eval,meta}.npz from the committed parts (same zip as release data-npz-2026-11-01).
set -euo pipefail
cd "$(dirname "$0")/.."
cat data_parts/techarena_data_npz.zip.part* > /tmp/techarena_data_npz.zip
echo "39e428787108ff6b63957b019af7cad67754bac329748fcc055416c7d32e5d7f  /tmp/techarena_data_npz.zip" | sha256sum -c -
python3 -I -c "import zipfile; zipfile.ZipFile('/tmp/techarena_data_npz.zip').extractall('.')"
rm -f /tmp/techarena_data_npz.zip
ls -la data/
