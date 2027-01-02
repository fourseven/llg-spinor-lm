#!/bin/bash
# Run from the repo root. Transfer only the explicitly listed files.
set -euo pipefail
export PYTHONUNBUFFERED=1 COPYFILE_DISABLE=1
stage=${1:?Specify ab, pilot, c or extra}
cli=${COLAB:-/Users/mathew/.local/bin/colab}
session="spin9-$stage-$$"
src=experiments/r9_cirno_spin_d1
out=results/r9_cirno_spin_d1
mkdir -p "$out"
temp=$(mktemp -d "$out/tmp.XXXXXX")
trap 'rm -rf "$temp"' EXIT
tar -czf "$temp/src.tgz" llg_spinor/{__init__,triton_su2,spin_d1}.py \
    experiments/{r2_common,r8_controlled_ablation}.py "$src"/*.py
"$cli" usage
"$cli" new -s "$session" --gpu T4
cleanup() {
    "$cli" stop -s "$session" || "$cli" stop -s "$session"
    "$cli" usage
    rm -rf "$temp"
}
trap cleanup EXIT
"$cli" usage
"$cli" upload -s "$session" "$temp/src.tgz" /content/src.tgz
if [[ "$stage" == ab && -f "$out/ab.json" ]]; then
    "$cli" upload -s "$session" "$out/ab.json" /content/ab.json
fi
cat > "$temp/remote.py" <<PY
import subprocess, sys
subprocess.check_call(["tar","xzf","/content/src.tgz","-C","/content"])
cmd = [sys.executable,"-u","-m","experiments.r9_cirno_spin_d1.run","$stage","--out","/content"]
with subprocess.Popen(cmd,cwd="/content",stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as job:
    for line in job.stdout:
        print(line,end="",flush=True)
    if job.wait():
        raise RuntimeError(f"stage exited with {job.returncode}")
PY
status=0
"$cli" exec -s "$session" --timeout 600 --file "$temp/remote.py" || status=$?
"$cli" download -s "$session" "/content/$stage.json" "$temp/$stage.json"
mv "$temp/$stage.json" "$out/$stage.json"
exit "$status"
