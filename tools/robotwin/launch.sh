#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
project=$PWD
base=$(dirname "$project")
here="$project/runs/robotwin30-20261220"
hx="$base/hexashell-hybrid-evaluation-20261205/task-skill-pilot-20261204/hexashell"
py="$base/envs/fastwam-libero-plus-eval-patched/bin/python"
[[ $1 =~ ^[0-7]$ && $2 =~ ^[a-z0-9_]+$ && $3 =~ ^[0-9]+$ && $4 =~ ^[a-z0-9-]+$ ]]
exec 8>>"$here/$(hostname)-gpu$1.lock"
flock -n 8
export ROBOTWIN_ASSETS_ROOT="$base/FastWAM/third_party/RoboTwin"
export ASSETS_PATH="$ROBOTWIN_ASSETS_ROOT"
export R5_REFERENCE="$base/llm4robot-continual-20261206"
export PYTHONPATH="$here/runtime:$hx:$project"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=$1 VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
unset PYRUALEAN_SKILL_FILE EVOHARNESS_HEXA_TASK_SKILL R5_CONTINUAL_OPERATOR
if [[ ${5:-baseline} == feedback ]]; then
    export ROBOTWIN_PROFILE=feedback
    here="$project/runs/robotwin-feedback-20261220"
else
    export ROBOTWIN_PROFILE=baseline
fi
dir="$here/episodes/$2-$3-$4"
mkdir -p "$here/episodes"
mkdir "$dir"
cd "$dir"
exec 4<&0 5>&1
exec timeout --kill-after=30s 8500s "$py" -Bu "$project/tools/robotwin/host.py" "$2" "$3" "$4" </dev/null >&2
