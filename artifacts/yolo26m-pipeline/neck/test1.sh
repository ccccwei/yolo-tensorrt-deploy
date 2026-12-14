set -eu
f=artifacts/yolo26m-pipeline/neck
lock=artifacts/yolo26m-pipeline/gpu.lock
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tools/engine_plugins
until [ -s "$f/sweep.so" ];do if grep -q 'error:' "$f/sweep.log"; then tail "$f/sweep.log"; exit 1;fi;sleep 1;done
for pair in '61 0 17' '69 18 35'; do
 set -- $pair
 flock "$lock" .venv-export/bin/python "$f/bench.py" "$f/sweep.so" "$f/first$1.json" --layer $1 --ref $2 --modes $(seq 0 $3)
done; date
