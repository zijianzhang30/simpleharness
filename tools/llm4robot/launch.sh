#!/usr/bin/env bash
# Run on the R5 host. The model stays on the client end of the SSH stream.
set -euo pipefail
cd "$(dirname "$0")/../.."
base=$(dirname "$PWD")
export PYRUALEAN_JOB_ROOT="$PWD" PYRUALEAN_R5_SOURCE_DIR="$PWD/tools/llm4robot"
default_decisions=60
if [[ ${R5_SUITE:-december} == original16 || $1 == L3-02 ]]; then default_decisions=120; fi
export PYRUALEAN_SEED="${R5_DEV_SEED:-73000}" PYRUALEAN_MAX_DECISIONS="${R5_MAX_DECISIONS:-$default_decisions}" PYRUALEAN_USE_SERVER_PROXY=0
[[ $PYRUALEAN_MAX_DECISIONS == 60 || $PYRUALEAN_MAX_DECISIONS == 120 ]] || exit 2
export PYRUALEAN_MODEL=gpt-6.2-sol PYRUALEAN_REASONING=high
export PYRUALEAN_CODEX_BIN="$base/pyrua_lean/deps/codex-0.171.0/node_modules/.bin/codex"
export R5_REFERENCE="$base/llm4robot-continual-20261206"
unset PYRUALEAN_SKILL_FILE PYRUALEAN_FIXED_PROGRAM PYRUALEAN_SAM3_CHECKPOINT PYRUALEAN_SAM3_PYTHON
exec 6<"$base/pyrua_lean/locks/gpu$3.lock"
flock -n 6
exec 4<&0 5>&1
launcher="$base/EvoHarness/runs/acquisition/physical-api-adoption-20261205/run_episode.sh"
if [[ ${R5_SUITE:-december} == original16 ]]; then
    # Use the installed release, including the original marker scene. Retain
    # the pinned launcher's GPU locks, dependency setup and episode logging.
    [[ $1 =~ ^(L1-0[1-5]|L2-0[1-7]|L3-0[1-4])$ ]] || exit 2
    # A running legacy queue can reach a slot already assigned to another
    # controller. Refuse a second simulation, including a transport retry.
    reservation="$PWD/runs/reservations/${1}_${2%-retry}"
    if [[ $2 =~ ^[a-z0-9-]+$ && -s $reservation ]]; then
        echo "Episode managed by another queue. See $reservation" >&2
        exit 75
    fi
    [[ $PYRUALEAN_SEED == 0 && ${R5_CONTACT_PROFILE:-} == stock && ${R5_NUT_START:-} == original ]] || exit 2
    [[ $(sha256sum "$launcher" | cut -d' ' -f1) == d45bfdb300a9e96aebe0ffe40a56aaa8b70e3a622b3cc37f125f00def1c1d254 ]] || {
        echo "Review the updated upstream launcher's task selection before use" >&2
        exit 2
    }
    exec bash <(sed '/^case "\$task" in$/,/^esac$/c\
case "$task" in L3-03|L3-04) native_wall_s=18000 ;; esac' "$launcher") "$@" >&2
fi
if [[ "$1" == L2-01 ]]; then
    exec bash "$PWD/deps/marker/launch.sh" "$@" >&2
fi
exec bash "$launcher" "$@" >&2
