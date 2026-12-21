#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
app="dist/DeFormer MLX.app"
r="$app/Contents/Resources"
if [[ -e "$app" ]]; then echo "Move the existing $app before building again."; exit 1; fi
mkdir -p "$app/Contents/MacOS" "$r"
swiftc -parse-as-library -O Main.swift -o "$app/Contents/MacOS/DeFormer"
cp Info.plist "$app/Contents/"
cp -R AppIcon.icns packages runtime core deformer_{s,m}.safetensors "$r/"
# Console scripts contain absolute shebangs and aren't used in the bundle.
if [[ -d "$r/packages/bin" ]]; then mv "$r/packages/bin" "$(mktemp -d)/bin"; fi
lib="$r/runtime/lib/libpython3.12.dylib"
install_name_tool -id @rpath/libpython3.12.dylib "$lib"
codesign --force --sign - "$lib"
python3 - "$r/runtime/lib/python3.12" <<'PY'
from pathlib import Path
import re,sys
for p in Path(sys.argv[1]).glob('_sysconfigdata*.py'):
    p.write_text(re.sub(r'/Users/[^/]+/[^"\s\x27]*?/cpython-3\.12[^/\s"\x27]*', '/usr/local',p.read_text()))
PY
codesign --force --sign - "$app"
codesign --verify --strict "$app"
"$r/runtime/bin/python3.12" -IB -c 'import sys; sys.path[:0]=[sys.argv[1]+"/core",sys.argv[1]+"/packages"]; import engine; print(engine.mx.default_device())' "$r"
