"""Join one NCU capture to ordered CUPTI launches and aggregate DRAM counters per layer.

Keep raw.csv alongside counters.csv for its units and original launch IDs.
ncu_profiled_ns is summed profiler time, not baseline latency. GB/s is decimal.
"""
import argparse
import csv
import math
from pathlib import Path
import re

DURATION = "gpu__time_duration.sum"
READ = "dram__bytes_read.sum"
WRITE = "dram__bytes_write.sum"
METRICS = (DURATION, READ, WRITE)
CORE = ("Kernel Name", *METRICS)
LAYER_FIELDS = ("layer_id", "name", "flops", "logical_bytes", "trace_us")


def read_rows(path, required, *, raw=False):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        if raw:
            header = next((r for r in rows if "ID" in r and "Kernel Name" in r), [])
        else:
            header = next(rows, [])
        if any(header.count(key) != 1 for key in required):
            raise ValueError(f"{path}: missing or duplicate required columns")
        records = []
        for row in rows:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"{path}:{rows.line_num}: malformed CSV row")
            records.append(dict(zip(header, row)))
    if not records:
        raise ValueError(f"{path}: empty table")
    return records


def number(value, *, integer=False, positive=False):
    text = value.strip()
    if "," in text and not re.fullmatch(r"[0-9]{1,3}(,[0-9]{3})+(\.[0-9]+)?", text):
        raise ValueError(f"Invalid numeric separators in {value!r}")
    n = float(text.replace(",", ""))
    if not math.isfinite(n) or n < 0 or (positive and not n) or (integer and not n.is_integer()):
        raise ValueError(f"Invalid metric value {value!r}")
    return int(n) if integer else n


def join(counters, kernels, layers):
    raw = read_rows(counters.with_name("raw.csv"), ("ID", *CORE), raw=True)
    units = raw.pop(0)
    if (units["ID"].strip() or units[DURATION].strip().lower() not in {"ns", "nsecond", "nanosecond"}
            or any(units[k].strip() not in {"B", "byte", "bytes"} for k in (READ, WRITE))):
        raise ValueError("Expected NCU base units (nanoseconds and bytes) in raw.csv")

    counts = read_rows(counters, ("kernel_index", *CORE))
    launches = read_rows(kernels, ("kernel_index", "layer_id", "kernel"))
    active = read_rows(layers, LAYER_FIELDS)
    if not len(raw) == len(counts) == len(launches):
        raise ValueError("Different launch counts in raw.csv, counters.csv and kernels.csv")
    first_id = int(raw[0]["ID"])
    result = []
    for index, (record, count, launch) in enumerate(zip(raw, counts, launches), 1):
        if (not record["ID"].strip().isdigit() or int(record["ID"]) != first_id + index - 1
                or launch["kernel_index"] != str(index) or count["kernel_index"] != str(index)):
            raise ValueError(f"Missing, duplicated or reordered launch at index {index}")
        if (launch["kernel"].strip() in {"", "N/A"} or launch["kernel"] != count["Kernel Name"]
                or any(record[key] != count[key] for key in CORE)):
            raise ValueError(f"Kernel or raw metric mismatch at index {index}")

        layer_id = launch["layer_id"]
        if not result or result[-1]["layer_id"] != layer_id:
            if len(result) >= len(active):
                raise ValueError("More launch groups than active layers")
            layer = active[len(result)]
            if (layer_id != str(len(result) + 1) or layer_id != layer["layer_id"]
                    or layer["name"].strip() in {"", "N/A"}):
                raise ValueError(f"Missing, duplicated or reordered layer at launch {index}")
            number(layer["flops"], integer=True)
            number(layer["logical_bytes"], integer=True)
            number(layer["trace_us"], positive=True)
            summary = {key: layer[key] for key in LAYER_FIELDS}
            summary.update(first_kernel=index, kernel_count=0, ncu_profiled_ns=0.0,
                           dram_read_bytes=0, dram_write_bytes=0)
            result.append(summary)
        summary = result[-1]
        summary["kernel_count"] += 1
        summary["ncu_profiled_ns"] += number(count[DURATION], positive=True)
        summary["dram_read_bytes"] += number(count[READ], integer=True)
        summary["dram_write_bytes"] += number(count[WRITE], integer=True)

    if len(result) != len(active):
        raise ValueError("Active layers without matching kernel launches")
    for layer, original in zip(result, active):
        layer["last_kernel"] = layer["first_kernel"] + layer["kernel_count"] - 1
        for key in ("first_kernel", "last_kernel"):
            if key in original and original[key] != str(layer[key]):
                raise ValueError(f"Launch range differs for layer {layer['layer_id']}")
        total = layer["dram_read_bytes"] + layer["dram_write_bytes"]
        layer["dram_bytes"] = total
        layer["ncu_dram_GB_s"] = total / layer["ncu_profiled_ns"]
        # Zero DRAM transactions leave arithmetic intensity undefined.
        layer["dram_flop_per_byte"] = number(layer["flops"]) / total if total else ""
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("counters", "kernels", "layers", "measured"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        result = join(args.counters, args.kernels, args.layers)
        with args.measured.open("x", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=result[0].keys())
            writer.writeheader()
            writer.writerows(result)
    except (ValueError, OSError, csv.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
