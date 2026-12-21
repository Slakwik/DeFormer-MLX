#!/bin/bash
set -eu
cd "$(dirname "$0")"
r="${1:-dist/DeFormer MLX.app}/Contents/Resources"
py="$r/runtime/bin/python3.12"
"$py" -IB music.py
for mode in balanced max eco; do
  mkdir "run-$mode"
  /usr/bin/time -p "$py" -IBu "$r/core/engine.py" "$PWD/music.wav" "$PWD/run-$mode" s "$mode" 25 drums,bass,vocals,piano,ac_guitar,e_guitar,wind,pitched_perc,keys,sitar,sfx,strings
done
"$py" -IB compare.py
