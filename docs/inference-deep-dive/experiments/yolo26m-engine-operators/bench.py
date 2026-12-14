"""Sequential, input-matched GPU compute benchmark for two or four static YOLO engines."""
import argparse
import csv
import gzip
import hashlib
import math
import json
from pathlib import Path
import statistics
import subprocess
import time

GPU_FIELDS = "temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu,memory.used"
# Balanced crossover: every engine occupies each position once per image.
ORDERS = {
    2: ((0, 1), (1, 0), (0, 1), (1, 0)),
    4: ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1)),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quantile(values, fraction):
    ordered = sorted(values)
    return ordered[round((len(ordered) - 1) * fraction)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", nargs=2, metavar=("NAME", "PATH"), action="append", required=True,
                        help="Pass two or four engines in the desired order")
    parser.add_argument("--plugin", nargs=2, metavar=("ENGINE_NAME", "SO"), action="append", default=[])
    parser.add_argument("--enqueue", metavar="ENGINE_NAME", action="append", default=[],
                        help="Disable CUDA Graph for this label only (launch-mode comparison)")
    for label in ("bus", "zidane", "output"):
        parser.add_argument("--" + label, type=Path, required=True)
    parser.add_argument("--trtexec", default="/usr/local/TensorRT/bin/trtexec")
    parser.add_argument("--iterations", type=int, default=600)
    parser.add_argument("--warmup-ms", type=int, default=800)
    args = parser.parse_args()
    engines = {name: Path(path).resolve() for name, path in args.engine}
    labels = list(engines)
    if len(labels) not in ORDERS or len(args.engine) != len(labels) or any(not name.isidentifier() for name in labels):
        parser.error("Give two or four unique engine names using letters, digits or underscores")
    plugins = {name: Path(path).resolve() for name, path in args.plugin}
    if plugins.keys() - engines.keys():
        parser.error("Plugin named an unknown engine")
    if set(args.enqueue) - engines.keys():
        parser.error("--enqueue named an unknown engine")
    paths = {"bus": args.bus.resolve(), "zidane": args.zidane.resolve()}
    if any(paths[im].stat().st_size != 3 * 640 * 640 * 4 for im in ("bus", "zidane")):
        parser.error("Each input must contain one packed FP32 NCHW image")
    if args.iterations < 1 or args.warmup_ms < 0:
        parser.error("Invalid iteration or warmup count")
    manifest = {kind: {name: {"path": str(path), "sha256": digest(path)} for name, path in files.items()}
                for kind, files in (("engines", engines), ("plugins", plugins), ("tensors", paths))}
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "inputs.json").write_text(json.dumps(manifest, indent=2) + "\n")
    samples = {label: [] for label in labels}
    runs = []
    orders = ORDERS[len(labels)]
    for order_id, order in enumerate(orders):
        for image in ("bus", "zidane"):
            # Rotate zidane's order to balance placement over time as well.
            run_order = order if image == "bus" else orders[(order_id + len(labels) // 2) % len(orders)]
            for index in run_order:
                label = labels[index]
                prefix = f"{order_id + 1}-{image}-{label}"
                times_path = out / (prefix + ".json")
                cmd = [args.trtexec, f"--loadEngine={engines[label]}", "--noDataTransfers",
                       "--infStreams=1", f"--loadInputs=images:{paths[image]}",
                       f"--warmUp={args.warmup_ms}", f"--iterations={args.iterations}",
                       "--duration=0", f"--exportTimes={times_path}"]
                if label not in args.enqueue:
                    cmd.append("--useCudaGraph")
                if label in plugins:
                    cmd.append(f"--staticPlugins={plugins[label]}")
                telemetry = []
                with (out / (prefix + ".log")).open("w") as log:
                    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
                    while proc.poll() is None:
                        values = subprocess.check_output(["nvidia-smi", "--query-gpu=" + GPU_FIELDS,
                                                          "--format=csv,noheader,nounits", "-i", "0"], text=True)
                        telemetry.append(values.strip())
                        time.sleep(.25)
                    if proc.returncode:
                        raise RuntimeError(f"{prefix} exited {proc.returncode}; see its log")
                rows = json.loads(times_path.read_text())
                if len(rows) < args.iterations or any(row["h2dMs"] or row["d2hMs"] for row in rows):
                    raise RuntimeError(f"Incomplete or unexpected timing data in {prefix}")
                values = [row["computeMs"] for row in rows]
                if not all(math.isfinite(x) and x > 0 for x in values):
                    raise ValueError(f"Unexpected GPU duration in {prefix}")
                samples[label].extend(values)
                with gzip.open(str(times_path) + ".gz", "wb") as dest:
                    dest.write(times_path.read_bytes())
                times_path.unlink()
                runs.append(dict(round=order_id+1, image=image, engine=label, n=len(rows),
                                 p50_ms=statistics.median(values), p95_ms=quantile(values, .95),
                                 p99_ms=quantile(values, .99), command=cmd, gpu_samples=telemetry))
                print(prefix, len(rows), runs[-1]["p50_ms"], flush=True)
    summary = {k: dict(n=len(v), p50_ms=statistics.median(v), p95_ms=quantile(v,.95),
                       p99_ms=quantile(v,.99)) for k,v in samples.items()}
    (out / "results.json").write_text(json.dumps(dict(summary=summary, runs=runs,
                                         gpu_fields=GPU_FIELDS, warmup_ms=args.warmup_ms), indent=2) + "\n")
    with (out / "runs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, ["round","image","engine","n","p50_ms","p95_ms","p99_ms"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(runs)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
