#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
[[ "$(uname -m)" == arm64 ]] || { echo "Apple Silicon required"; exit 1; }
command -v uv >/dev/null || { echo "Install uv first"; exit 1; }
uv python install 3.12.11
py=$(uv python find --managed-python 3.12.11)
prefix=$(dirname "$(dirname "$py")")
mkdir -p runtime/{lib,bin}
cp "$py" runtime/bin/python3.12
cp -R "$prefix/lib/"{libpython3.12.dylib,python3.12} runtime/lib/
uv pip install --python "$py" --target packages -r requirements.txt
base=https://huggingface.co/facebook/DeFormer/resolve/5e8783ca563f997dc697bc10c0241a1e42d63ee7
for name in deformer_s.pt deformer_m.pt; do
    if [[ ! -f "$name" ]]; then
        curl -fL --retry 3 "$base/$name" -o "$name.part"
        mv "$name.part" "$name"
    fi
done
shasum -a 256 -c <<'HASHES'
b29e871046261030f0d8a589d7d5f6db57b5779897cd9c0c4ede0c9f18dd2718  deformer_s.pt
71e7349625f591af13ecfb2a6dee3411f80609be7066bb278826ef0952d6f7ae  deformer_m.pt
HASHES
uv run --no-project --python "$py" --with torch==2.16.0 --with numpy==2.5.5 convert.py
