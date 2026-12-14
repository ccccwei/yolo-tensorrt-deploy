"""Rebuild a YOLO26m graph with the control's builder settings and a private copy of its timing cache."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("seed_cache", type=Path)
    parser.add_argument("output_prefix", type=Path, help="New prefix for the engine, layer map, log and timing cache")
    parser.add_argument("--plugin", type=Path)
    parser.add_argument("--trtexec", default="/usr/local/TensorRT/bin/trtexec")
    args = parser.parse_args()
    source, seed, prefix = (p.resolve() for p in (args.model, args.seed_cache, args.output_prefix))
    def artifact(extension):
        return prefix.parent / (prefix.name + "." + extension)

    prefix.parent.mkdir(exist_ok=True, parents=True)
    if any(prefix.parent.glob(prefix.name + ".*")):
        parser.error("Output prefix is already in use")
    cache, engine, layers = (artifact(ext) for ext in ("cache", "engine", "layers.json"))
    shutil.copyfile(seed, cache)
    cmd = [args.trtexec, f"--onnx={source}", f"--saveEngine={engine}", "--fp16",
           "--memPoolSize=workspace:1024", "--skipInference", "--profilingVerbosity=detailed",
           "--builderOptimizationLevel=3", f"--timingCacheFile={cache}", f"--exportLayerInfo={layers}"]
    if args.plugin:
        cmd.append(f"--staticPlugins={args.plugin.resolve()}")
    record = dict(command=cmd, onnx_sha256=sha(source), seed_sha256=sha(seed),
                  plugin_sha256=sha(args.plugin) if args.plugin else None)
    start = time.monotonic()
    with artifact("build.log").open("x") as log:
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    record.update(wall_s=time.monotonic()-start, returncode=result.returncode,
                  engine_sha256=sha(engine) if engine.is_file() else None)
    artifact("build.json").write_text(json.dumps(record, indent=2) + "\n")
    result.check_returncode()
    print(f"{engine.name}: {record['engine_sha256']}", flush=True)


if __name__ == "__main__":
    main()
