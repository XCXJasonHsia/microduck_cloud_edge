source .venv/bin/activate
export PYTHONPATH="$PWD/src:$PYTHONPATH"

python scripts/infer_policy.py --walking ./data/onnx/pollen-robotics/microduck-policies/alpha_walking.onnx --new-cmd-obs "$@"
