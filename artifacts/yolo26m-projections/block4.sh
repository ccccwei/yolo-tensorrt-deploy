set -e
e=docs/inference-deep-dive/experiments/yolo26m-engine-operators/evidence
p="$e/projections"
(cd "$p" && sha256sum -c SHA256SUMS)
tmp=$(mktemp -d)
for img in bus zidane; do
  for variant in old tail; do
    ncu="$p/ncu-$img"
    if [ "$variant" = old ]; then ncu="$e/ncu/experiment/ncu-combo-$img"; fi
    python3 tools/engine_profile/projection_counters.py "$p/$variant-$img.tsv" "$ncu" \
      "$p/confirm/inputs.json" "$variant" "$img" "$tmp/$variant-$img.csv"
    cmp "$tmp/$variant-$img.csv" "$p/$variant-$img.csv"
  done
done
