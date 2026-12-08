"""Tests for the deterministic BENCHMARKS.md / COMMUNITY_BENCHMARKS.md generator."""

import contextlib
import io
import random
import tempfile
import unittest
from pathlib import Path

from bench.render import (
    REGION_BEGIN,
    REGION_END,
    RenderError,
    apply_region,
    format_metric,
    main,
    render_benchmarks,
    render_community_region,
)
from bench.render import _capacity_line
from bench.spec import corpus_digest, load_suite, server_capacity
from bench.store import load_store, parse_result, write_result

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "render"
SUITE_PATH = FIXTURES / "suite.toml"
SUITE = load_suite(SUITE_PATH)
GOLDEN = FIXTURES / "expected_BENCHMARKS.md"


def _result(box, build, version, runs, provenance="suite", **extra):
    data = {
        "schema": 1,
        "suite_version": SUITE.version,
        "corpus_digest": corpus_digest(SUITE),
        "provenance": provenance,
        "box": box,
        "build": build,
        "warpgrid": {"version": version, "commit": version[-7:] if "-g" in version else "deadbee"},
        "measured_at": "2026-12-01",
        "runs": runs,
    }
    data.update(extra)
    return data


def _prose(mode, conc, sse, pure, ttft):
    return {
        "mode": mode, "workload": "prose", "method": "sse", "concurrency": conc,
        "metrics": {"sse_wall_tok_s": sse, "pure_decode_tok_s": pure, "median_ttft_ms": ttft},
    }


def fixture_results() -> list[dict]:
    """The fixed set of result documents rendered by every test in this module."""
    return [
        _result("small-box", "tiny-q4", "v0.1.0", [
            _prose("lossless", 1, 40.26, 45.5, 210.0),
            {"mode": "lossless", "workload": "code", "method": "sse", "concurrency": 1,
             "metrics": {"pure_decode_tok_s": 47.0, "compile_pass": 1, "compile_total": 1}, "checked": ["c1"]},
        ]),
        _result("big-box", "tiny-q4", "v0.1.0", [
            _prose("lossless", 1, 150.0, 160.0, 90.0),
            _prose("lossless", 8, 900.0, 1000.0, 300.0),
        ]),
        _result("big-box", "tiny-q4", "v0.2.0", [
            _prose("lossless", 1, 155.0, 165.0, 88.0),
            _prose("lossless", 8, 700.0, 800.0, 310.0),
            {"mode": "lossless", "workload": "code", "method": "sse", "concurrency": 1,
             "metrics": {"pure_decode_tok_s": 170.0, "compile_pass": 0, "compile_total": 1}, "checked": ["c1"]},
        ]),
        _result("big-box", "big-bf16", "v0.0.9-3-gabc1234", [
            {"mode": "lossless + spec k=7", "workload": "niah-128k", "method": "sse", "concurrency": 64,
             "metrics": {"sse_wall_tok_s": [1126.6, 1301.1], "median_ttft_ms": 6330.4},
             "shape": {"prompt_tokens": 131000, "output_tokens": 64}},
            {"mode": "lossless", "workload": "prose", "method": "cli", "concurrency": 1,
             "metrics": {"decode_tok_s": 12.3456}},
        ], provenance="legacy", source="BENCHMARKS.md section 2 (hand-written)",
            notes=["Measured before the suite existed.", "Second note."]),
    ]


class _Store:
    """A temporary result store filled with :func:`fixture_results`."""

    def __enter__(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "results"
        for data in fixture_results():
            write_result(self.root, SUITE, data)
        self.results = load_store(self.root, SUITE)
        return self

    def __exit__(self, *exc):
        self._tmp.cleanup()


def _render() -> str:
    with _Store() as store:
        return render_benchmarks(SUITE, store.results)


def _section(text: str, heading: str) -> str:
    """Return the text from ``heading`` up to the next heading of the same or higher level."""
    level = len(heading) - len(heading.lstrip("#"))
    start = text.index(heading + "\n")
    rest = text[start + len(heading) + 1:]
    for line_start, line in _lines_with_offsets(rest):
        hashes = len(line) - len(line.lstrip("#"))
        if line.startswith("#") and hashes <= level:
            return text[start:start + len(heading) + 1 + line_start]
    return text[start:]


def _lines_with_offsets(text: str):
    offset = 0
    for line in text.splitlines(keepends=True):
        yield offset, line
        offset += len(line)


class FormatTest(unittest.TestCase):
    def test_throughput_uses_one_decimal_and_thousands_separators(self):
        self.assertEqual(format_metric("pure_decode_tok_s", 1126.649), "1,126.6")
        self.assertEqual(format_metric("pure_decode_tok_s", 80), "80.0")

    def test_ranges_use_an_en_dash(self):
        self.assertEqual(format_metric("sse_wall_tok_s", (337.6, 353.0)), "337.6–353.0")

    def test_counts_are_integers(self):
        self.assertEqual(format_metric("context_tokens", 153406), "153,406")

    def test_seconds_and_gib_use_two_decimals(self):
        self.assertEqual(format_metric("ttft_s", 1.5), "1.50")
        self.assertEqual(format_metric("peak_rss_gib", 8.765), "8.77")


class RenderBenchmarksTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = _render()

    def test_title_and_generated_notice(self):
        self.assertTrue(self.text.startswith("# `warpgrid` Benchmarks & Performance Metrics\n"))
        self.assertIn("python3 -m bench.render", self.text)
        self.assertIn("suite v1", self.text)
        self.assertIn("Do not edit by hand", self.text)

    def test_methodology_comes_from_the_suite(self):
        method = _section(self.text, "## Measurement Methodology")
        self.assertIn("| `prose` | prose | 1 | 128 | 2,048 |", method)
        self.assertIn("| `code` | code | 1 | 512 | 4,096 |", method)
        self.assertIn("`c++ -std=c++20 -fsyntax-only -x c++ {src}`", method)
        self.assertIn("SSE Wall", method)
        self.assertIn("Pure Decode", method)

    def test_coverage_lists_every_box_with_its_status(self):
        coverage = _section(self.text, "## Coverage")
        self.assertIn("| Small Box 16 GB | Mini boxes | 16 GB | 12 GB | 100.0 GB/s | measured | v0.1.0 |", coverage)
        self.assertIn("| Big Box 128 GB | Desktop boxes | 128 GB | 100 GB | 400.5 GB/s | measured | v0.2.0 |", coverage)
        self.assertIn("| Quiet Box 64 GB | Desktop boxes | 64 GB | 48 GB | not measured | not yet measured | — |", coverage)
        self.assertIn("| Future Pair | Desktop boxes | 2× 64 GB | 96 GB | not measured | planned | — |", coverage)

    def test_tiers_appear_in_suite_order(self):
        self.assertLess(self.text.index("## 1. Mini boxes"), self.text.index("## 2. Desktop boxes"))

    def test_build_that_does_not_fit_is_marked(self):
        small = _section(self.text, "### Small Box 16 GB")
        self.assertIn("#### Big BF16 (`big-bf16`)", small)
        self.assertIn("Does not fit", small)

    def test_capacity_line_for_a_build_that_fits(self):
        small = _section(self.text, "### Small Box 16 GB")
        self.assertIn("Fits: one server at 4,096 tokens for `prose`, `code`, up to", small)

    def test_untested_and_planned_boxes_say_not_yet_measured(self):
        self.assertIn("Not yet measured.", _section(self.text, "### Quiet Box 64 GB"))
        self.assertIn("Planned", _section(self.text, "### Future Pair"))

    def test_suite_result_table_uses_present_metrics_in_fixed_order(self):
        small = _section(self.text, "#### Tiny Q4 (`tiny-q4`)")
        self.assertIn(
            "| Mode | Workload | Method | c | SSE Wall (tok/s) | Pure Decode (tok/s) | Median TTFT (ms) | Compile |",
            small,
        )
        self.assertIn("| lossless | prose | sse | 1 | 40.3 | 45.5 | 210.0 | — |", small)
        self.assertIn("| lossless | code | sse | 1 | — | 47.0 | — | 1/1 |", small)

    def test_latest_suite_result_is_shown_with_its_version(self):
        big = _section(self.text, "### Big Box 128 GB")
        self.assertIn("`v0.2.0`", big)
        self.assertIn("| lossless | prose | sse | 8 | 700.0 | 800.0 | 310.0 | — |", big)
        self.assertNotIn("| 900.0 |", big.split("Change vs")[0])

    def test_release_deltas_flag_regressions(self):
        big = _section(self.text, "### Big Box 128 GB")
        self.assertIn("Change vs `v0.1.0`", big)
        self.assertIn("| lossless | prose | sse | 8 | Pure Decode (tok/s) | 1,000.0 | 800.0 | -20.0% | REGRESSION |", big)
        self.assertIn("| lossless | prose | sse | 1 | Pure Decode (tok/s) | 160.0 | 165.0 | +3.1% | ok |", big)

    def test_legacy_rows_show_provenance_ranges_shape_and_notes(self):
        big = _section(self.text, "### Big Box 128 GB")
        legacy = _section(big, "#### Big BF16 (`big-bf16`)")
        self.assertIn("Legacy", legacy)
        self.assertIn("BENCHMARKS.md section 2 (hand-written)", legacy)
        self.assertIn("`v0.0.9-3-gabc1234`", legacy)
        self.assertIn("1,126.6–1,301.1", legacy)
        self.assertIn("131,000 in / 64 out", legacy)
        self.assertIn("12.3", legacy)
        self.assertIn("> - Measured before the suite existed.", legacy)
        self.assertIn("> - Second note.", legacy)

    def test_cross_platform_table_compares_latest_suite_results(self):
        cross = _section(self.text, "## Cross-Platform Comparison")
        self.assertIn("### Tiny Q4 (`tiny-q4`)", cross)
        self.assertIn("| Small Box 16 GB | Mini boxes | `v0.1.0` | 45.5 | — |", cross)
        self.assertIn("| Big Box 128 GB | Desktop boxes | `v0.2.0` | 165.0 | 800.0 |", cross)
        self.assertNotIn("Big BF16", cross)

    def test_output_does_not_depend_on_result_order(self):
        with _Store() as store:
            shuffled = list(store.results)
            random.Random(7).shuffle(shuffled)
            self.assertEqual(render_benchmarks(SUITE, shuffled), self.text)

    def test_output_is_stable_across_calls(self):
        self.assertEqual(_render(), self.text)

    def test_output_ends_with_single_newline(self):
        self.assertTrue(self.text.endswith("\n"))
        self.assertFalse(self.text.endswith("\n\n"))

    def test_golden_file(self):
        self.assertEqual(self.text, GOLDEN.read_text(encoding="utf-8"))

    def test_empty_store_still_renders_every_box(self):
        text = render_benchmarks(SUITE, [])
        for box in SUITE.boxes.values():
            self.assertIn(f"### {box.title}", text)
        self.assertIn("No suite results yet.", text)


def _table_lines(text: str) -> list[list[str]]:
    """Group consecutive table lines of ``text`` into tables."""
    tables, current = [], []
    for line in text.splitlines():
        if line.startswith("|"):
            current.append(line)
        elif current:
            tables.append(current)
            current = []
    if current:
        tables.append(current)
    return tables


def _cells(line: str) -> int:
    return line.count("|") - 1


class HostileTextTest(unittest.TestCase):
    def test_result_text_cannot_break_tables_or_add_headings(self):
        hostile = _result("big-box", "big-bf16", "v0.0.9-3-gabc1234", [
            {"mode": "fast | evil\n# injected heading", "workload": "w|x", "method": "sse\r\n\\|y\\\\|z",
             "concurrency": 1, "metrics": {"decode_tok_s": 1.0}, "shape": {"a|b": "c\nd"}},
        ], provenance="legacy", source="line one\n# injected source", notes=["note\n# injected note"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_result(root, SUITE, hostile)
            text = render_benchmarks(SUITE, load_store(root, SUITE))
        self.assertNotIn("\n# injected", text)
        for table in _table_lines(text):
            widths = {_cells(line) for line in table}
            self.assertEqual(len(widths), 1, table)


class VersionTieTest(unittest.TestCase):
    def test_equal_distance_versions_render_the_same_in_any_order(self):
        docs = [
            _result("big-box", "tiny-q4", "v0.1.0-1-gaaaa111", [_prose("lossless", 1, 1.0, 2.0, 3.0)]),
            _result("big-box", "tiny-q4", "v0.1.0-1-gbbbb222", [_prose("lossless", 1, 4.0, 5.0, 6.0)]),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for doc in docs:
                write_result(root, SUITE, doc)
            results = load_store(root, SUITE)
        self.assertEqual(render_benchmarks(SUITE, results), render_benchmarks(SUITE, list(reversed(results))))
        self.assertIn("Suite result `v0.1.0-1-gbbbb222`", render_benchmarks(SUITE, list(reversed(results))))


class CommunityRegionTest(unittest.TestCase):
    def test_region_covers_only_the_mini_tier(self):
        with _Store() as store:
            region = render_community_region(SUITE, store.results)
        self.assertIn("Small Box 16 GB", region)
        self.assertNotIn("Big Box 128 GB", region)

    def test_apply_region_replaces_only_the_marked_block(self):
        doc = f"# Title\n\nhand text\n\n{REGION_BEGIN}\nold\n{REGION_END}\n\nfooter\n"
        out = apply_region(doc, "new body\n")
        self.assertEqual(out, f"# Title\n\nhand text\n\n{REGION_BEGIN}\nnew body\n{REGION_END}\n\nfooter\n")

    def test_apply_region_is_idempotent(self):
        doc = f"a\n{REGION_BEGIN}\nold\n{REGION_END}\nb\n"
        once = apply_region(doc, "x\n")
        self.assertEqual(apply_region(once, "x\n"), once)

    def test_crlf_document_keeps_its_line_endings(self):
        doc = f"# Title\r\nhand\r\n{REGION_BEGIN}\r\nold\r\n{REGION_END}\r\nfooter\r\n"
        out = apply_region(doc, "a\nb\n")
        self.assertEqual(out, f"# Title\r\nhand\r\n{REGION_BEGIN}\r\na\r\nb\r\n{REGION_END}\r\nfooter\r\n")

    def test_missing_or_duplicated_markers_are_errors(self):
        for doc in ("no markers\n", f"{REGION_BEGIN}\n", f"{REGION_END}\n{REGION_BEGIN}\n",
                    f"{REGION_BEGIN}\n{REGION_END}\n{REGION_BEGIN}\n{REGION_END}\n"):
            with self.subTest(doc=doc):
                with self.assertRaises(RenderError):
                    apply_region(doc, "x\n")


class CliTest(unittest.TestCase):
    def setUp(self):
        self.store = _Store().__enter__()
        self.dir = self.store.root.parent
        self.bench_md = self.dir / "BENCHMARKS.md"
        self.community_md = self.dir / "COMMUNITY_BENCHMARKS.md"
        self.community_md.write_text(f"# Community\n\n{REGION_BEGIN}\n{REGION_END}\n\nGuide.\n", encoding="utf-8")

    def tearDown(self):
        self.store.__exit__(None, None, None)

    def _run(self, *extra):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main([
                "--suite", str(SUITE_PATH), "--root", str(self.store.root),
                "--benchmarks", str(self.bench_md), "--community", str(self.community_md), *extra,
            ])
        return code, out.getvalue()

    def test_write_then_check_passes(self):
        code, _ = self._run()
        self.assertEqual(code, 0)
        self.assertEqual(self.bench_md.read_text(encoding="utf-8"), render_benchmarks(SUITE, self.store.results))
        self.assertIn("Small Box 16 GB", self.community_md.read_text(encoding="utf-8"))
        self.assertIn("Guide.", self.community_md.read_text(encoding="utf-8"))
        code, _ = self._run("--check")
        self.assertEqual(code, 0)

    def test_check_reports_stale_files_without_writing(self):
        self._run()
        self.bench_md.write_text("hand edit\n", encoding="utf-8")
        code, out = self._run("--check")
        self.assertEqual(code, 1)
        self.assertIn(str(self.bench_md), out)
        self.assertEqual(self.bench_md.read_text(encoding="utf-8"), "hand edit\n")

    def test_check_reports_a_missing_file(self):
        code, out = self._run("--check")
        self.assertEqual(code, 1)
        self.assertIn(str(self.bench_md), out)

    def test_crlf_community_file_is_preserved_outside_the_region(self):
        self.community_md.write_bytes(f"# Community\r\n\r\n{REGION_BEGIN}\r\n{REGION_END}\r\n\r\nGuide.\r\n".encode())
        self._run()
        data = self.community_md.read_bytes()
        self.assertTrue(data.startswith(b"# Community\r\n\r\n"))
        self.assertTrue(data.endswith(b"\r\n\r\nGuide.\r\n"))
        self.assertNotIn(b"\r\r", data)
        self.assertEqual(self._run("--check")[0], 0)

    def test_check_treats_crlf_benchmarks_as_stale(self):
        self._run()
        self.bench_md.write_bytes(self.bench_md.read_bytes().replace(b"\n", b"\r\n"))
        code, out = self._run("--check")
        self.assertEqual(code, 1)
        self.assertIn(str(self.bench_md), out)

    def test_invalid_store_fails_cleanly(self):
        bad = self.store.root / "mini" / "small-box" / "tiny-q4" / "v9.9.9.json"
        bad.write_text("{", encoding="utf-8")
        code, out = self._run("--check")
        self.assertEqual(code, 1)
        self.assertIn(str(bad), out)


class SharedCapacityTest(unittest.TestCase):
    def test_capacity_line_shows_the_ladder_the_runner_executes(self):
        suite = load_suite(Path(__file__).resolve().parents[2] / "bench" / "suite.toml")
        for box in suite.boxes.values():
            for build_id in box.builds:
                server_len, cap = server_capacity(suite, box.id, build_id)
                if not cap.fits:
                    continue
                with self.subTest(box=box.id, build=build_id):
                    line = _capacity_line(suite, box, suite.builds[build_id])
                    ladder = ", ".join(str(c) for c in cap.ladder)
                    self.assertIn(f"{server_len:,} tokens", line)
                    self.assertIn(f"ladder c={ladder})", line)
                    self.assertEqual(line.count("ladder c="), 1)


class SuiteNotesTest(unittest.TestCase):
    def test_suite_result_notes_are_rendered(self):
        data = _result("small-box", "tiny-q4", "v0.1.0", [_prose("lossless", 1, 40.0, 45.0, 200.0)],
                       notes=["compile check skipped for rust: compiler not installed"])
        text = render_benchmarks(SUITE, [parse_result(data, SUITE)])
        self.assertIn("> - compile check skipped for rust: compiler not installed", text)


if __name__ == "__main__":
    unittest.main()
