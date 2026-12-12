#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python=.venv/bin/python
# Accept --save_video on either side of the optional layout and --preview.
video=()
args=()
for arg in "$@"; do
    if [[ $arg == --save_video ]]; then
        video=(--save_video)
    else
        args+=("$arg")
    fi
done
set -- "${args[@]}"
if [[ ${1:-} == --list ]]; then
    exec "$python" scripts/build_scene.py --list
fi
layout=complete
if [[ $# -gt 0 && $1 != --* ]]; then
    layout=$1
    shift
fi
if [[ ${1:-} == --preview ]]; then
    shift
    exec "$python" scripts/preview_scene.py "$layout" "${video[@]}" "$@"
fi
"$python" scripts/build_scene.py "$layout"
if [[ ${1:-} == --build-only ]]; then
    exit 0
fi
models=data/onnx/pollen-robotics/microduck-policies
exec "$python" scripts/infer_policy.py --scene "scenes/generated/$layout.xml" \
    --walking "$models/velstand.onnx" --new-cmd-obs "${video[@]}" "$@"
