set -e
evidence=docs/inference-deep-dive/experiments/yolo26m-engine-operators/evidence
(cd "$evidence/multiscale" && sha256sum -c SHA256SUMS)
tmp=$(mktemp -d)
python3 tools/engine_profile/multiscale.py "$evidence/multiscale" "$evidence/projections" "$tmp/groups.csv"
cmp "$tmp/groups.csv" "$evidence/multiscale/groups.csv"
