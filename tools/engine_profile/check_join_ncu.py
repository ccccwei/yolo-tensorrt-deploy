"""Synthetic CPU-only fixtures for join_ncu. No profiler or real measurement files."""
import csv
from pathlib import Path
import tempfile
import unittest

from join_ncu import CORE, LAYER_FIELDS, join


class CounterJoinTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def run_case(self, edit=None):
        records = [["_Z4same", "50", "1,024", "76"], ["_Z4tail", "150", "400", "500"],
                   ["_Z4same", "100", "0", "0"]]
        tables = {
            "raw": [["NCU preamble"], ["ID", *CORE], ["", "", "nsecond", "byte", "byte"],
                    *[[i, *r] for i, r in enumerate(records, 17)]],
            "counters": [["kernel_index", *CORE], *[[i, *r] for i, r in enumerate(records, 1)]],
            "kernels": [["kernel_index", "layer_id", "kernel"],
                        [1, 1, "_Z4same"], [2, 1, "_Z4tail"], [3, 2, "_Z4same"]],
            "layers": [[*LAYER_FIELDS, "first_kernel", "last_kernel"],
                       [1, "two launches", 6000, 8000, 0.5, 1, 2], [2, "copy", 0, 4096, 3.0, 3, 3]],
        }
        if edit:
            edit(tables)
        for name, rows in tables.items():
            with (self.folder / f"{name}.csv").open("w", newline="") as out:
                csv.writer(out).writerows(rows)
        return join(*(self.folder / f"{name}.csv" for name in ("counters", "kernels", "layers")))

    def test_ordered_aggregation(self):
        first, second = self.run_case()
        self.assertEqual(first["kernel_count"], 2)
        self.assertEqual(first["dram_read_bytes"], 1424)
        self.assertEqual(first["dram_write_bytes"], 576)
        self.assertEqual(first["dram_bytes"], 2000)
        self.assertEqual(first["dram_flop_per_byte"], 3)
        self.assertEqual(first["ncu_profiled_ns"], 200)
        self.assertEqual(first["ncu_dram_GB_s"], 10)
        self.assertEqual(float(first["trace_us"]), 0.5)
        self.assertEqual(second["first_kernel"], 3)
        self.assertEqual(second["dram_flop_per_byte"], "")

    def test_missing_rows(self):
        for name in ("counters", "raw", "kernels", "layers"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.run_case(lambda t: t[name].pop())

    def test_bad_fields(self):
        for name, row, col, value in (
            ("raw", 2, 2, "usecond"), ("raw", 2, 3, "Kbyte"), ("raw", 4, 0, 17),
            ("raw", 4, 2, "99"), ("counters", 2, 0, 1), ("kernels", 2, 0, 1),
            ("kernels", 1, 2, "_Z4tail"), ("kernels", 3, 1, 1), ("layers", 2, 0, 1),
            ("layers", 1, 2, "N/A"), ("layers", 1, 4, "nan"), ("kernels", 2, 1, 2),
        ):
            with self.subTest(name=name, row=row, column=col), self.assertRaises(ValueError):
                self.run_case(lambda t: t[name][row].__setitem__(col, value))

    def test_bad_metrics_even_if_raw_agrees(self):
        for col, value in ((2, "0"), (2, "nan"), (2, "N/A"), (3, "-1"), (3, "1,23"),
                           (3, "N/A"), (4, "0.5"), (4, "inf"), (4, "N/A")):
            def corrupt(tables):
                tables["raw"][3][col] = tables["counters"][1][col] = value

            with self.subTest(column=col, value=value), self.assertRaises(ValueError):
                self.run_case(corrupt)


if __name__ == "__main__":
    unittest.main()
