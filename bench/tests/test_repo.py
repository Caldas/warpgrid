"""Checks on the committed result store, the generated documents and the release tooling around them."""

import contextlib
import io
import subprocess
import unittest
from pathlib import Path

from bench.render import DEFAULT_BENCHMARKS, DEFAULT_COMMUNITY, REGION_BEGIN, REGION_END, main as render_main
from bench.spec import load_suite
from bench.store import DEFAULT_ROOT, DEFAULT_SUITE, load_store

REPO_ROOT = Path(__file__).resolve().parents[2]

HAND_MEASURED = {
    "M5 Max Qwen4 NVFP4 hill-climb": [
        "66.9", "80.3", "57.8", "621.0", "181.9", "264.6", "282.2", "331.2", "535.8", "211.5", "318.7", "383.2",
        "436.2", "1,299.2", "241.0", "403.9", "520.8", "600.9", "2,098.4", "104.1", "107.3", "107.8", "274.4",
        "239.7", "349.6", "344.9", "416.3", "509.0", "337.6–353.0", "402.1–403.3", "1,415.9–1,976.4", "276.9",
        "432.5", "454.3–470.2", "523.6–534.6", "2,099.8–2,388.3", "90.9", "112.0", "343.5", "413.1", "437.0",
        "505.7", "2,548.7", "90.5", "121.3", "378.7", "437.5", "1,453.3", "506.7", "581.4", "2,077.7", "78.7",
        "97.0", "106.2", "123.3",
    ],
    "M5 Max code generation with DFlash 2": [
        "138.8", "153.8", "142.5", "148.6", "180.2", "193.5", "159.4", "182.0", "128.3", "135.4", "191.8",
        "207.0", "115.2", "132.3", "119.4", "134.0", "154.8", "187.2", "76.2", "80.5", "98.8", "107.1",
    ],
    "M5 Max Inkling hill-climb": [
        "72.9", "82.8", "73.4", "83.4", "208.3", "149.7", "193.9", "183.4", "253.3", "1,540.3", "166.5", "222.5",
        "198.9", "283.6", "6,151.6", "167.8", "226.4", "206.0", "301.1", "12,552.0", "45.9", "140.8", "178.7",
        "197.1", "260.7", "287.1", "13,770.0",
    ],
    "Cross-platform Qwen4 NVFP4": [
        "230.4", "1,126.6", "1,301.1", "2,505.9", "3,335.5", "3,089.7", "4,554.6", "709.3", "251.3", "1,221.1",
        "1,410.4", "2,525.7", "3,480.7", "3,151.7", "4,767.9", "675.7", "189.5", "1,806.1", "2,144.6", "278.1",
        "302.3", "2,076.9", "2,505.8", "54.3", "234.2", "289.3", "409.0", "612.9", "497.6", "808.5", "6,330.4",
        "103.8", "112.9", "329.7", "430.1", "779.4", "572.0", "961.9", "5,805.8", "40.6", "51.7", "162.7",
        "196.7", "284.9", "405.1", "346.6", "529.7", "8,169.4", "94.4", "84.3", "233.7", "298.1", "343.7",
        "492.6", "409.6", "638.7", "7,174.5",
    ],
    "MI350X steady-state": [
        "233.2", "1,473.1", "4,712.4", "7,214.0", "8.87", "249.8", "1,632.2", "5,035.8", "7,863.6", "8.14",
    ],
    "Mac mini and long context": [
        "13.5", "15.8", "30.3", "153,781", "1,936.27", "79.4", "8.77", "164,131", "155.13", "1,058.0", "15.5",
        "25,800", "340.01", "75.9", "34,854", "170.81", "48,303", "248.81", "61,756", "288.48", "77,619",
        "296.64", "93,801", "292.52", "112,815", "347.66", "126,440", "257.98", "141,842", "309.38", "153,406",
        "277.65", "41.4",
    ],
    "Mac mini 100K+ incremental prefill": [
        "116,182", "1,922.71", "60.4", "497.34", "233.6", "129,907", "261.15", "52.4", "72.81", "188.1",
        "134,724", "84.83", "56.4", "30.70", "155.9",
    ],
    "RTX 4050 Inkling Q3": [
        "8.8", "5.7", "13.0", "14.5", "22.1", "25.7", "19.2", "17.6", "25.8", "21.4", "32.9", "27.1",
        "18.0", "1.04", "48,415", "606.47", "79.8", "96,833", "1,719.92", "56.3", "1.68",
    ],
}


M5, MINI, R4050 = "m5max-128gb", "macmini-m4-16gb", "rtx-4050-laptop-6gb"
QN, IN = "qwen4-35b-a3b-nvfp4", "inkling-2-mini-nvfp4"
LEGACY_RUNS = [
    (M5, QN, "v0.7.5", "e7174d7", ("lossless", "prose", "sse", 8), {"sse_wall_tok_s": 66.7, "pure_decode_tok_s": 75.8}),
    (M5, QN, "v0.7.5", "e7174d7", ("fast-fp8", "prose", "sse", 64), {"sse_wall_tok_s": 78.3, "pure_decode_tok_s": 88.1}),
    (M5, QN, "v0.7.5-14-gf40f766", "f40f766", ("lossless", "prose", "sse", 32),
     {"sse_wall_tok_s": 211.5, "pure_decode_tok_s": 318.7}),
    (M5, QN, "v0.7.5-14-gf40f766", "f40f766", ("fast-fp8", "prose", "sse", 8),
     {"sse_wall_tok_s": 239.7, "pure_decode_tok_s": 349.6}),
    (M5, QN, "v0.7.5-16-g141566b", "141566b", ("lossless", "prose", "sse", 64),
     {"sse_wall_tok_s": 520.8, "pure_decode_tok_s": 600.9, "median_ttft_ms": 2098.4}),
    (M5, QN, "v0.7.5-16-g141566b", "141566b", ("fast-fp8", "prose", "sse", 32),
     {"sse_wall_tok_s": (337.6, 353.0), "pure_decode_tok_s": (402.1, 403.3), "median_ttft_ms": (1415.9, 1976.4)}),
    (M5, QN, "v0.7.5-16-g141566b", "141566b", ("fast-fp8+dflash2", "prose", "cli", 1), {"decode_tok_s": 123.35}),
    (M5, QN, "v0.7.5-16-g141566b", "141566b", ("dflash2", "code-cpp-spsc", "sse", 4),
     {"sse_wall_tok_s": 142.5, "pure_decode_tok_s": 148.6}),
    (M5, QN, "v0.7.5-16-g141566b", "141566b", ("fast-fp8+nvfp4-dense", "prose", "sse", 1),
     {"sse_wall_tok_s": 90.5, "pure_decode_tok_s": 121.3, "median_ttft_ms": 360.2}),
    (M5, QN, "v0.7.5-23-g34ac462", "34ac462", ("lossless+kv-nvme", "niah-164k", "sse", 1),
     {"context_tokens": 164131, "ttft_s": 155.13, "prefill_tok_s": 1058.0, "decode_tok_s": 15.72, "niah_pass": 1,
      "niah_total": 1}),
    (M5, IN, "v0.7.5", "e7174d7", ("lossless", "prose", "sse", 64), {"sse_wall_tok_s": 167.8, "pure_decode_tok_s": 226.4}),
    (M5, IN, "v0.7.5-14-gf40f766", "f40f766", ("lossless", "prose", "sse", 8),
     {"sse_wall_tok_s": 183.4, "pure_decode_tok_s": 253.3, "median_ttft_ms": 1540.3}),
    (M5, IN, "v0.7.5-14-gf40f766", "f40f766", ("dflash2", "prose", "sse", 32),
     {"sse_wall_tok_s": 178.7, "pure_decode_tok_s": 260.7, "median_ttft_ms": 7210.0}),
    (M5, IN, "v0.7.5-14-gf40f766", "f40f766", ("dflash2", "code-cpp-spsc", "sse", 8),
     {"sse_wall_tok_s": 154.8, "pure_decode_tok_s": 187.2}),
    ("mi350x-288gb", QN, "v0.7.4-15-g05121b8", "05121b8", ("lossless", "prose", "sse", 64),
     {"sse_wall_tok_s": 3089.7, "pure_decode_tok_s": 4554.6, "median_ttft_ms": 709.3}),
    ("mi350x-288gb", QN, "v0.7.4-15-g05121b8", "05121b8", ("fast-fp8", "prose", "cli", 1), {"decode_tok_s": 251.3}),
    ("mi350x-288gb", QN, "v0.7.3", "aedb222", ("fast-fp8", "steady-1k", "steady-state", 64),
     {"steady_state_tok_s": 7863.6, "step_ms": 8.14}),
    ("rtx-pro-6000-96gb", QN, "v0.7.5", "e7174d7", ("fast-fp8+dflash2", "prose", "cli", 1), {"decode_tok_s": 302.3}),
    ("rtx-pro-6000-96gb", QN, "v0.7.5", "e7174d7", ("lossless", "prose", "sse", 64),
     {"sse_wall_tok_s": 1806.1, "pure_decode_tok_s": 2144.6}),
    ("dgx-spark-tp2", QN, "v0.7.5", "e7174d7", ("fast-fp8", "prose", "sse", 1),
     {"sse_wall_tok_s": 103.8, "pure_decode_tok_s": 112.9}),
    ("dgx-spark-tp2", QN, "v0.7.5", "e7174d7", ("lossless", "prose", "sse", 64),
     {"sse_wall_tok_s": 497.6, "pure_decode_tok_s": 808.5, "median_ttft_ms": 6330.4}),
    ("dgx-spark-128gb", QN, "v0.7.5", "e7174d7", ("dflash2", "prose", "cli", 1), {"decode_tok_s": 51.7}),
    ("dgx-spark-128gb", QN, "v0.7.5", "e7174d7", ("fast-fp8+dflash2", "prose", "cli", 1), {"decode_tok_s": 84.3}),
    ("dgx-spark-128gb", QN, "v0.7.5", "e7174d7", ("lossless", "prose", "sse", 32),
     {"sse_wall_tok_s": 284.9, "pure_decode_tok_s": 405.1}),
    (MINI, "qwen4-35b-a3b-q3", "v0.7.5-1-gedd549f", "edd549f", ("fast-fp8", "long-context-131k", "sse", 1),
     {"sse_wall_tok_s": 13.5, "pure_decode_tok_s": 15.8, "tool_call_pass": 5, "tool_call_total": 5}),
    (MINI, "qwen4-35b-a3b-q3", "v0.7.5-22-gb93a0ff", "b93a0ff", ("fast-fp8", "capacity-1m", "cli", 1),
     {"decode_tok_s": 11.25}),
    (MINI, "qwen4-35b-a3b-q3", "v0.7.5-24-ge3e6410", "e3e6410", ("fast-fp8", "niah-154k", "sse", 1),
     {"context_tokens": 153781, "ttft_s": 1936.27, "prefill_tok_s": 79.4, "decode_tok_s": 7.59,
      "peak_rss_gib": 8.77}),
    (MINI, "qwen4-35b-a3b-q3", "v0.7.5-28-g7239304", "7239304", ("fast-fp8", "session-turn-05", "sse", 1),
     {"context_tokens": 77619, "ttft_s": 296.64, "prefill_tok_s": 53.3, "decode_tok_s": 9.51, "peak_rss_gib": 8.71}),
    (MINI, "qwen4-35b-a3b-q3", "v0.7.5-30-g54ae5fd", "54ae5fd", ("fast-fp8-baseline", "prefill-turn-1", "sse", 1),
     {"context_tokens": 116182, "ttft_s": 1922.71, "prefill_tok_s": 60.4, "decode_tok_s": 7.64}),
    (MINI, "qwen4-35b-a3b-q3", "v0.7.5-30-g54ae5fd", "54ae5fd", ("fast-fp8", "prefill-turn-1", "sse", 1),
     {"context_tokens": 116182, "ttft_s": 497.34, "prefill_tok_s": 233.6, "decode_tok_s": 6.95,
      "peak_rss_gib": 8.73}),
    (MINI, "qwen4-35b-a3b-q3", "v0.7.5-30-g54ae5fd", "54ae5fd", ("fast-fp8", "prefill-turn-2", "sse", 1),
     {"context_tokens": 129907, "ttft_s": 72.81, "prefill_tok_s": 188.1, "decode_tok_s": 6.96, "peak_rss_gib": 8.70}),
    (MINI, "qwen4-35b-a3b-q3", "v0.7.5-30-g54ae5fd", "54ae5fd", ("fast-fp8-baseline", "prefill-turn-3", "sse", 1),
     {"context_tokens": 134724, "ttft_s": 84.83, "prefill_tok_s": 56.4, "decode_tok_s": 8.20}),
    (MINI, "qwen4-35b-a3b-q2", "v0.7.0", "9a37e49", ("lossless", "long-context-131k", "sse", 1),
     {"sse_wall_tok_s": 30.3}),
    (MINI, "inkling-2-mini-q3", "v0.5.2", "bf616f0", ("kv-int4", "decode-16k", "cli", 1), {"decode_tok_s": 15.5}),
    (R4050, "inkling-2-mini-q3-hybrid", "v0.7.0-9-gf3c463d", "f3c463d", ("kv-int4", "decode-131k", "cli", 1),
     {"decode_tok_s": 8.76}),
    (R4050, "inkling-2-mini-q3-hybrid", "v0.7.0-10-ga54a754", "a54a754",
     ("kv-int4+dflash2-k5", "decode-16k", "cli", 1), {"decode_tok_s": 32.87}),
    (R4050, "inkling-2-mini-q3-hybrid", "v0.7.0-10-ga54a754", "a54a754",
     ("kv-int4+dflash2-k4+snapshots", "decode-131k", "cli", 1), {"decode_tok_s": 25.71, "load_s": 1.04}),
    (R4050, "inkling-2-mini-q3-hybrid", "v0.7.0-8-g4cc0792", "4cc0792", ("kv-int4", "niah-97k-cold", "sse", 1),
     {"context_tokens": 96833, "ttft_s": 1719.92, "prefill_tok_s": 56.3, "decode_tok_s": 4.30, "niah_pass": 3,
      "niah_total": 3}),
]
LEGACY_NOTES = [
    (M5, QN, "v0.7.5", "465.69 GB/s"),
    (M5, QN, "v0.7.5", "59.68 TFLOPS"),
    (R4050, "inkling-2-mini-q3-hybrid", "v0.7.0-8-g4cc0792", "1,719,271.5 ms"),
    (R4050, "inkling-2-mini-q3-hybrid", "v0.7.0-8-g4cc0792", "96,823"),
    (R4050, "inkling-2-mini-q3-hybrid", "v0.7.0-8-g4cc0792", "520 MiB"),
    (R4050, "inkling-2-mini-q3-hybrid", "v0.7.0-9-gf3c463d", "commit was not recorded"),
    (R4050, "inkling-2-mini-q3-hybrid", "v0.7.0-9-gf3c463d", "278.89 ms/tok"),
    (R4050, "inkling-2-mini-q3-hybrid", "v0.7.0-9-gf3c463d", "114.18 ms/tok"),
    (R4050, "inkling-2-mini-q3-hybrid", "v0.7.0-9-gf3c463d", "(63, 101, 85, 124, 127)"),
    (R4050, "inkling-2-mini-q3-hybrid", "v0.7.0-10-ga54a754", "175.87 ms/tok"),
    (R4050, "inkling-2-mini-q3-hybrid", "v0.7.0-10-ga54a754", "76.99 ms/tok"),
    (R4050, "inkling-2-mini-q3-hybrid", "v0.7.0-10-ga54a754", "68.90 ms/tok"),
    (R4050, "inkling-2-mini-q3-hybrid", "v0.7.0-10-ga54a754", "42.83 ms/tok"),
    (R4050, "inkling-2-mini-q3-hybrid", "v0.7.0-8-g4cc0792", "105 MiB host RAM"),
    (R4050, "inkling-2-mini-q3-hybrid", "v0.7.0-8-g4cc0792", "cp_end = 96,832"),
    (MINI, "qwen4-35b-a3b-q3", "v0.7.5-30-g54ae5fd", "4,719 ms/chunk"),
    (MINI, "qwen4-35b-a3b-q3", "v0.7.5-30-g54ae5fd", "~174K"),
    (MINI, "qwen4-35b-a3b-q3", "v0.7.5-30-g54ae5fd", "mega_T=4096"),
    (MINI, "qwen4-35b-a3b-q3", "v0.7.5-30-g54ae5fd", "exact commit was not recorded"),
    (M5, QN, "v0.7.5-23-g34ac462", "63.6 ms/tok"),
    (M5, QN, "v0.7.5-23-g34ac462", "TG-49281, Halifax"),
    (MINI, "qwen4-35b-a3b-q3", "v0.7.5-23-g34ac462", "Pistachio gelato"),
    (MINI, "qwen4-35b-a3b-q3", "v0.7.5-24-ge3e6410", "Dr. Elena Vance"),
    (MINI, "qwen4-35b-a3b-q3", "v0.7.5-24-ge3e6410", "0750–0751"),
    (MINI, "qwen4-35b-a3b-q3", "v0.7.5-28-g7239304", "--max-seq-len 262144 --max-slots 1"),
    (MINI, "qwen4-35b-a3b-q3", "v0.7.5-28-g7239304", "7,202 hot experts (8.57 GiB)"),
    (MINI, "qwen4-35b-a3b-q3", "v0.7.5-28-g7239304", "idx_comp_k 0.16 GiB"),
]

def _render_check() -> int:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return render_main(["--check"])


class CommittedStoreTest(unittest.TestCase):
    def setUp(self):
        self.suite = load_suite(DEFAULT_SUITE)
        self.results = load_store(DEFAULT_ROOT, self.suite)

    def test_store_validates_and_covers_every_measured_box(self):
        boxes = {r.box for r in self.results}
        measured = {b.id for b in self.suite.boxes.values() if b.status == "measured"}
        self.assertEqual(measured - boxes, set())

    def _result(self, box, build, version):
        found = [r for r in self.results if (r.box, r.build, r.version) == (box, build, version)]
        self.assertEqual(len(found), 1, (box, build, version))
        return found[0]

    def test_backfilled_runs_keep_their_identity_and_values(self):
        for box, build, version, commit, key, metrics in LEGACY_RUNS:
            with self.subTest(box=box, version=version, key=key):
                result = self._result(box, build, version)
                self.assertEqual((result.commit, result.provenance), (commit, "legacy"))
                runs = {run.key: run for run in result.runs}
                self.assertIn(key, runs)
                self.assertEqual({m: runs[key].metrics.get(m) for m in metrics}, metrics)

    def test_incremental_prefill_runs_are_pinned_with_their_shapes(self):
        rows = [
            (1, 116182, 0, 116182, (1922.71, 60.4, 7.64), (497.34, 233.6, 6.95), 8.73, 820.9),
            (2, 129907, 116213, 13694, (261.15, 52.4, 8.67), (72.81, 188.1, 6.96), 8.70, 821.8),
            (3, 134724, 129938, 4786, (84.83, 56.4, 8.20), (30.70, 155.9, 6.33), 8.71, 822.1),
        ]
        result = self._result(MINI, "qwen4-35b-a3b-q3", "v0.7.5-30-g54ae5fd")
        runs = {run.key: run for run in result.runs}
        self.assertEqual(len(runs), 6)
        for turn, total, cached, new, before, after, rss, swap in rows:
            shape = {"cached_tokens": cached, "new_tokens": new, "output_tokens": 32}
            for mode, (ttft, prefill, decode), extra_shape, extra in (
                ("fast-fp8-baseline", before, {}, {}),
                ("fast-fp8", after, {"swap_used_mb": swap}, {"peak_rss_gib": rss}),
            ):
                with self.subTest(turn=turn, mode=mode):
                    run = runs[(mode, f"prefill-turn-{turn}", "sse", 1)]
                    self.assertEqual(run.shape, dict(shape, **extra_shape))
                    self.assertEqual(run.metrics, dict(context_tokens=total, ttft_s=ttft, prefill_tok_s=prefill,
                                                       decode_tok_s=decode, **extra))

    def test_backfilled_notes_keep_figures_without_a_metric(self):
        for box, build, version, needle in LEGACY_NOTES:
            with self.subTest(box=box, version=version, needle=needle):
                self.assertIn(needle, " ".join(self._result(box, build, version).notes))

    def test_backfilled_results_are_legacy_with_a_source(self):
        legacy = [r for r in self.results if r.provenance == "legacy"]
        self.assertTrue(legacy)
        for result in legacy:
            self.assertTrue(result.source)


class GeneratedDocumentsTest(unittest.TestCase):
    def test_committed_documents_match_the_renderer(self):
        self.assertEqual(_render_check(), 0)

    def test_community_document_has_one_generated_region_and_keeps_its_hand_written_sections(self):
        text = DEFAULT_COMMUNITY.read_text()
        self.assertEqual(text.count(REGION_BEGIN), 1)
        self.assertEqual(text.count(REGION_END), 1)
        outside = text.split(REGION_BEGIN)[0] + text.split(REGION_END)[1]
        for heading in ("Hardware & Model Compatibility Matrix", "Vulkan compute kernels", "Generic CPU engine",
                        "Tested Models & Quantizations", "How to Submit Results"):
            self.assertIn(heading, outside)

    def test_every_hand_measured_figure_survives(self):
        generated = DEFAULT_BENCHMARKS.read_text() + DEFAULT_COMMUNITY.read_text().split(REGION_BEGIN)[1]
        for table, figures in HAND_MEASURED.items():
            missing = [f for f in figures if f not in generated]
            self.assertEqual(missing, [], table)

    def test_benchmarks_links_the_theory_and_recipe_documents(self):
        text = DEFAULT_BENCHMARKS.read_text()
        for doc in ("THEORY-METAL.md", "THEORY-QWEN4.md", "THEORY-RTX6000.md", "RECIPES.md", "bench/README.md"):
            self.assertIn(f"]({doc})", text)


class ReleaseToolingTest(unittest.TestCase):
    def test_make_targets_render_and_check(self):
        for target, flag in (("bench-render", "bench.render"), ("bench-check", "--check")):
            out = subprocess.run(["make", "-n", target], cwd=REPO_ROOT, capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn(flag, out.stdout)

    def test_ci_runs_the_bench_tests_and_the_drift_check(self):
        workflow = (REPO_ROOT / ".github" / "workflows" / "bench.yml").read_text()
        self.assertIn("make bench-test", workflow)
        self.assertIn("make bench-check", workflow)

    def test_release_procedure_is_documented_and_linked(self):
        readme = (REPO_ROOT / "bench" / "README.md").read_text()
        for needle in ("python3 -m bench.run", "make bench-render", "make bench-check", "legacy"):
            self.assertIn(needle, readme)
        for doc in ("README.md", "RECIPES.md"):
            self.assertIn("bench/README.md", (REPO_ROOT / doc).read_text(), doc)


if __name__ == "__main__":
    unittest.main()
