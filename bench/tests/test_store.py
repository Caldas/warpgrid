"""Tests for benchmark result files, the committed result store and release comparison."""

import contextlib
import copy
import dataclasses
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from bench.spec import corpus_digest, load_suite
from bench.store import (
    ResultError,
    compare,
    incomparable_reason,
    load_result,
    load_store,
    main,
    parse_result,
    previous_release,
    release_key,
    result_path,
    version_key,
    write_result,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SUITE = load_suite(REPO_ROOT / "bench" / "suite.toml")


def suite_result(version: str = "v0.8.0", **overrides) -> dict:
    """Return a valid suite-provenance result for the M5 Max 128 GB Qwen4 build."""
    data = {
        "schema": 1,
        "suite_version": SUITE.version,
        "corpus_digest": corpus_digest(SUITE),
        "provenance": "suite",
        "box": "m5max-128gb",
        "build": "qwen4-35b-a3b-nvfp4",
        "warpgrid": {"version": version, "commit": "abc1234"},
        "measured_at": "2026-12-07",
        "runs": [
            {
                "mode": "lossless",
                "workload": "prose",
                "method": "sse",
                "concurrency": 1,
                "metrics": {"sse_wall_tok_s": 57.8, "pure_decode_tok_s": 80.3, "median_ttft_ms": 621.0},
            },
            {
                "mode": "lossless",
                "workload": "code",
                "method": "sse",
                "concurrency": 1,
                "metrics": {"pure_decode_tok_s": 90.0, "compile_pass": 4, "compile_total": 5},
                "checked": ["code-cpp-spsc-ring", "code-cpp-lru-cache", "code-py-async-backoff", "code-rust-bst", "code-go-worker-pool"],
            },
        ],
    }
    data.update(overrides)
    return data


def legacy_result(**overrides) -> dict:
    """Return a valid legacy-provenance result with hand-measured figures."""
    data = suite_result(version="v0.7.5-12-g141566b")
    data.update(
        provenance="legacy",
        source="BENCHMARKS.md section 1 (hand-written)",
        runs=[
            {
                "mode": "fast-fp8 + WARPGRID_Q4_NVFP4_HEAD=1",
                "workload": "niah-164k",
                "method": "sse",
                "concurrency": 32,
                "metrics": {"sse_wall_tok_s": [337.6, 353.0], "median_ttft_ms": [1415.9, 1976.4]},
                "shape": {"prompt_tokens": 86, "output_tokens": 128},
            }
        ],
        notes=["fast-fp8 wins at low concurrency on M5 Max."],
    )
    data.update(overrides)
    return data


class ParseResultTest(unittest.TestCase):
    def assertResultError(self, data: dict, fragment: str):
        with self.assertRaises(ResultError) as ctx:
            parse_result(data, SUITE)
        self.assertIn(fragment, str(ctx.exception))

    def test_valid_suite_result_parses(self):
        result = parse_result(suite_result(), SUITE)
        self.assertEqual(result.box, "m5max-128gb")
        self.assertEqual(result.build, "qwen4-35b-a3b-nvfp4")
        self.assertEqual(result.tier, "desktop")
        self.assertEqual(result.version, "v0.8.0")
        self.assertEqual(result.provenance, "suite")
        self.assertEqual(len(result.runs), 2)
        self.assertEqual(result.runs[0].metrics["pure_decode_tok_s"], 80.3)
        self.assertEqual(result.runs[0].key, ("lossless", "prose", "sse", 1))

    def test_valid_legacy_result_parses_with_ranges_and_free_labels(self):
        result = parse_result(legacy_result(), SUITE)
        self.assertEqual(result.provenance, "legacy")
        self.assertEqual(result.source, "BENCHMARKS.md section 1 (hand-written)")
        self.assertEqual(result.runs[0].metrics["sse_wall_tok_s"], (337.6, 353.0))
        self.assertEqual(result.runs[0].shape, {"prompt_tokens": 86, "output_tokens": 128})
        self.assertEqual(result.notes, ("fast-fp8 wins at low concurrency on M5 Max.",))

    def test_unknown_schema_is_rejected(self):
        self.assertResultError(suite_result(schema=2), "schema")

    def test_unknown_box_is_rejected(self):
        self.assertResultError(suite_result(box="toaster"), "toaster")

    def test_build_not_listed_for_box_is_rejected(self):
        self.assertResultError(suite_result(build="inkling-2-mini-q3"), "inkling-2-mini-q3")

    def test_suite_version_and_digest_must_be_in_history(self):
        self.assertResultError(suite_result(corpus_digest="f" * 64), "history")
        self.assertResultError(suite_result(suite_version=99), "history")

    def test_legacy_results_are_also_checked_against_history(self):
        self.assertResultError(legacy_result(corpus_digest="0" * 64), "history")

    def test_unknown_provenance_is_rejected(self):
        self.assertResultError(suite_result(provenance="vibes"), "vibes")

    def test_legacy_result_needs_a_source(self):
        data = legacy_result()
        del data["source"]
        self.assertResultError(data, "source")

    def test_suite_run_workload_must_be_in_suite(self):
        data = suite_result()
        data["runs"][0]["workload"] = "niah-164k"
        self.assertResultError(data, "niah-164k")

    def test_suite_run_mode_must_be_a_build_mode(self):
        data = suite_result()
        data["runs"][0]["mode"] = "kv-int4"
        self.assertResultError(data, "kv-int4")

    def test_suite_runs_cannot_use_ranges(self):
        data = suite_result()
        data["runs"][0]["metrics"]["pure_decode_tok_s"] = [70.0, 80.0]
        self.assertResultError(data, "pure_decode_tok_s")

    def test_suite_results_cannot_come_from_a_dirty_tree(self):
        self.assertResultError(suite_result(version="v0.8.0-dirty"), "dirty")

    def test_unknown_metric_is_rejected(self):
        data = suite_result()
        data["runs"][0]["metrics"]["vibes_per_second"] = 1.0
        self.assertResultError(data, "vibes_per_second")

    def test_negative_or_boolean_metric_is_rejected(self):
        for value in (-1.0, True, "fast"):
            with self.subTest(value=value):
                data = suite_result()
                data["runs"][0]["metrics"]["pure_decode_tok_s"] = value
                self.assertResultError(data, "pure_decode_tok_s")

    def test_inverted_range_is_rejected(self):
        data = legacy_result()
        data["runs"][0]["metrics"]["sse_wall_tok_s"] = [353.0, 337.6]
        self.assertResultError(data, "sse_wall_tok_s")

    def test_compile_pass_cannot_exceed_total(self):
        data = suite_result()
        data["runs"][1]["metrics"]["compile_pass"] = 6
        self.assertResultError(data, "compile_pass")

    def test_pass_and_total_ranges_are_checked_without_crashing(self):
        ok = legacy_result()
        ok["runs"][0]["metrics"].update(compile_pass=4, compile_total=[5, 6])
        parse_result(ok, SUITE)
        for passed, total in (([6, 7], 5), (7, [5, 6]), ([5, 7], [5, 6]), ([6, 7], [5, 7])):
            with self.subTest(passed=passed, total=total):
                bad = legacy_result()
                bad["runs"][0]["metrics"].update(compile_pass=passed, compile_total=total)
                self.assertResultError(bad, "compile_pass")

    def test_suite_compile_score_must_name_the_prompts_it_checked(self):
        missing = suite_result()
        del missing["runs"][1]["checked"]
        self.assertResultError(missing, "checked")
        short = suite_result()
        short["runs"][1]["checked"] = short["runs"][1]["checked"][:4]
        self.assertResultError(short, "checked")
        foreign = suite_result()
        foreign["runs"][1]["checked"][0] = "prose-bandwidth"
        self.assertResultError(foreign, "checked")
        twice = suite_result()
        twice["runs"][1]["checked"][1] = twice["runs"][1]["checked"][0]
        self.assertResultError(twice, "checked")

    def test_results_of_an_older_suite_version_are_not_held_to_current_workloads(self):
        upgraded = dataclasses.replace(SUITE, version=SUITE.version + 1,
                                       corpus_digests=SUITE.corpus_digests + ((SUITE.version + 1, "f" * 64),))
        old = suite_result()
        old["runs"][1]["checked"][0] = "code-retired-prompt"
        old["runs"][1]["workload"] = "code-v1"
        result = parse_result(old, upgraded)
        self.assertEqual(result.runs[1].checked[0], "code-retired-prompt")
        current = suite_result()
        current["runs"][1]["checked"][0] = "code-retired-prompt"
        self.assertResultError(current, "checked")

    def test_pass_count_without_total_is_rejected(self):
        data = suite_result()
        del data["runs"][1]["metrics"]["compile_total"]
        self.assertResultError(data, "compile_total")

    def test_concurrency_must_be_positive(self):
        data = suite_result()
        data["runs"][0]["concurrency"] = 0
        self.assertResultError(data, "concurrency")

    def test_duplicate_run_keys_are_rejected(self):
        data = suite_result()
        data["runs"].append(copy.deepcopy(data["runs"][0]))
        self.assertResultError(data, "duplicate")

    def test_empty_runs_are_rejected(self):
        self.assertResultError(suite_result(runs=[]), "runs")

    def test_commit_must_be_a_hex_hash(self):
        for commit in ("abc", "ABC1234", "141566b / d36dced", "`x`"):
            with self.subTest(commit=commit):
                self.assertResultError(suite_result(warpgrid={"version": "v0.8.0", "commit": commit}), "commit")

    def test_measured_at_must_be_a_date(self):
        for value in ("yesterday", "2026-12-07\n# x", ""):
            with self.subTest(value=value):
                self.assertResultError(suite_result(measured_at=value), "measured_at")

    def test_bad_version_is_rejected(self):
        self.assertResultError(suite_result(version="banana"), "banana")


class VersionKeyTest(unittest.TestCase):
    def test_versions_sort_by_release_then_commits_since(self):
        versions = ["v0.8.0", "v0.7.10", "v0.7.5-3-gabc1234", "v0.7.5", "v1.0.0"]
        self.assertEqual(
            sorted(versions, key=version_key),
            ["v0.7.5", "v0.7.5-3-gabc1234", "v0.7.10", "v0.8.0", "v1.0.0"],
        )

    def test_release_key_breaks_ties_between_equal_distances(self):
        a, b = "v0.1.0-1-gaaaa111", "v0.1.0-1-gbbbb222"
        self.assertEqual(version_key(a), version_key(b))
        self.assertLess(release_key(a), release_key(b))

    def test_unparseable_version_raises(self):
        with self.assertRaises(ResultError):
            version_key("latest")


class StoreTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_result_path_is_tier_box_build_version(self):
        path = result_path(self.root, SUITE, "m5max-128gb", "qwen4-35b-a3b-nvfp4", "v0.8.0")
        self.assertEqual(path, self.root / "desktop" / "m5max-128gb" / "qwen4-35b-a3b-nvfp4" / "v0.8.0.json")

    def test_write_then_load_round_trips(self):
        path = write_result(self.root, SUITE, suite_result())
        self.assertTrue(path.is_file())
        result = load_result(path, SUITE, root=self.root)
        self.assertEqual(result.version, "v0.8.0")

    def test_written_files_are_canonical_and_byte_stable(self):
        data = suite_result()
        path = write_result(self.root, SUITE, data)
        first = path.read_bytes()
        reordered = dict(reversed(list(data.items())))
        write_result(self.root, SUITE, reordered)
        self.assertEqual(path.read_bytes(), first)
        self.assertTrue(first.endswith(b"\n"))
        self.assertEqual(json.loads(first), json.loads(json.dumps(data)))

    def test_invalid_result_is_not_written(self):
        with self.assertRaises(ResultError):
            write_result(self.root, SUITE, suite_result(box="toaster"))
        self.assertEqual(list(self.root.rglob("*.json")), [])

    def test_load_store_orders_by_tier_box_build_version(self):
        write_result(self.root, SUITE, suite_result(version="v0.8.0"))
        write_result(self.root, SUITE, suite_result(version="v0.7.10"))
        mini = suite_result(version="v0.8.0", box="macmini-m4-16gb", build="qwen4-35b-a3b-q3")
        write_result(self.root, SUITE, mini)
        results = load_store(self.root, SUITE)
        self.assertEqual(
            [(r.box, r.version) for r in results],
            [("macmini-m4-16gb", "v0.8.0"), ("m5max-128gb", "v0.7.10"), ("m5max-128gb", "v0.8.0")],
        )

    def test_file_in_the_wrong_place_is_rejected(self):
        path = write_result(self.root, SUITE, suite_result())
        wrong = self.root / "datacenter" / "m5max-128gb" / "qwen4-35b-a3b-nvfp4" / "v0.8.0.json"
        wrong.parent.mkdir(parents=True)
        path.rename(wrong)
        with self.assertRaises(ResultError) as ctx:
            load_store(self.root, SUITE)
        self.assertIn(str(wrong), str(ctx.exception))

    def test_invalid_json_names_the_file(self):
        bad = self.root / "desktop" / "m5max-128gb" / "qwen4-35b-a3b-nvfp4" / "v0.8.0.json"
        bad.parent.mkdir(parents=True)
        bad.write_text("{not json", encoding="utf-8")
        with self.assertRaises(ResultError) as ctx:
            load_store(self.root, SUITE)
        self.assertIn(str(bad), str(ctx.exception))

    def test_empty_store_loads_as_empty_list(self):
        self.assertEqual(load_store(self.root, SUITE), [])

    def test_committed_store_is_valid(self):
        load_store(REPO_ROOT / "bench" / "results", SUITE)


class CompareTest(unittest.TestCase):
    def _pair(self, before: dict, after: dict):
        old = suite_result(version="v0.7.10")
        new = suite_result(version="v0.8.0")
        old["runs"][0]["metrics"].update(before)
        new["runs"][0]["metrics"].update(after)
        return parse_result(old, SUITE), parse_result(new, SUITE)

    def _delta(self, deltas, metric):
        return next(d for d in deltas if d.metric == metric and d.key == ("lossless", "prose", "sse", 1))

    def test_drop_beyond_noise_is_a_regression(self):
        old, new = self._pair({"pure_decode_tok_s": 100.0}, {"pure_decode_tok_s": 90.0})
        delta = self._delta(compare(old, new, noise=0.05), "pure_decode_tok_s")
        self.assertAlmostEqual(delta.change, -0.10)
        self.assertTrue(delta.regression)

    def test_drop_within_noise_is_not_a_regression(self):
        old, new = self._pair({"pure_decode_tok_s": 100.0}, {"pure_decode_tok_s": 97.0})
        self.assertFalse(self._delta(compare(old, new, noise=0.05), "pure_decode_tok_s").regression)

    def test_higher_ttft_is_a_regression_and_lower_is_not(self):
        old, new = self._pair({"median_ttft_ms": 600.0}, {"median_ttft_ms": 700.0})
        self.assertTrue(self._delta(compare(old, new, noise=0.05), "median_ttft_ms").regression)
        old, new = self._pair({"median_ttft_ms": 700.0}, {"median_ttft_ms": 600.0})
        self.assertFalse(self._delta(compare(old, new, noise=0.05), "median_ttft_ms").regression)

    def test_fewer_compiling_programs_is_a_regression(self):
        old = parse_result(suite_result(version="v0.7.10"), SUITE)
        data = suite_result(version="v0.8.0")
        data["runs"][1]["metrics"]["compile_pass"] = 3
        new = parse_result(data, SUITE)
        delta = next(d for d in compare(old, new, noise=0.05) if d.metric == "compile_pass")
        self.assertTrue(delta.regression)

    def test_runs_or_metrics_present_on_one_side_only_are_skipped(self):
        old = parse_result(suite_result(version="v0.7.10"), SUITE)
        data = suite_result(version="v0.8.0")
        data["runs"] = data["runs"][:1]
        del data["runs"][0]["metrics"]["median_ttft_ms"]
        new = parse_result(data, SUITE)
        metrics = {(d.key, d.metric) for d in compare(old, new, noise=0.05)}
        self.assertEqual(
            metrics,
            {(("lossless", "prose", "sse", 1), "sse_wall_tok_s"), (("lossless", "prose", "sse", 1), "pure_decode_tok_s")},
        )

    def test_range_values_are_not_compared(self):
        old = parse_result(legacy_result(), SUITE)
        new = parse_result(legacy_result(warpgrid={"version": "v0.8.0", "commit": "abc1234"}), SUITE)
        self.assertEqual(compare(old, new, noise=0.05), [])

    def test_invalid_noise_is_rejected(self):
        old, new = self._pair({}, {})
        for noise in (float("nan"), -0.1, float("inf")):
            with self.subTest(noise=noise):
                with self.assertRaises(ResultError):
                    compare(old, new, noise=noise)

    def test_results_from_different_suite_versions_are_not_compared(self):
        old, new = self._pair({}, {})
        older_suite = dataclasses.replace(old, suite_version=old.suite_version + 1)
        self.assertIn("suite", incomparable_reason(older_suite, new))
        with self.assertRaises(ResultError):
            compare(older_suite, new, noise=0.05)
        self.assertIsNone(incomparable_reason(old, new))

    def test_runs_with_different_shapes_are_skipped(self):
        old = suite_result(version="v0.7.10")
        new = suite_result(version="v0.8.0")
        old["runs"][0]["shape"] = {"prompt_tokens": 86, "output_tokens": 128}
        new["runs"][0]["shape"] = {"prompt_tokens": 1030, "output_tokens": 256}
        new["runs"][0]["metrics"]["pure_decode_tok_s"] = 10.0
        deltas = compare(parse_result(old, SUITE), parse_result(new, SUITE), noise=0.05)
        self.assertNotIn(("lossless", "prose", "sse", 1), {d.key for d in deltas})
        self.assertIn(("lossless", "code", "sse", 1), {d.key for d in deltas})

    def test_previous_release_is_the_latest_older_version_on_the_same_box_and_build(self):
        results = [
            parse_result(suite_result(version=v), SUITE) for v in ("v0.7.5", "v0.7.10", "v0.8.0", "v0.9.0")
        ]
        results.append(parse_result(suite_result(version="v0.7.11", box="dgx-spark-128gb"), SUITE))
        prev = previous_release(results, "m5max-128gb", "qwen4-35b-a3b-nvfp4", "v0.8.0")
        self.assertEqual(prev.version, "v0.7.10")
        self.assertIsNone(previous_release(results, "m5max-128gb", "qwen4-35b-a3b-nvfp4", "v0.7.5"))


class ComparisonIdentityTest(unittest.TestCase):
    def _legacy_like_suite(self, version):
        data = suite_result(version=version)
        data.update(provenance="legacy", source="hand-measured")
        return data

    def test_legacy_and_suite_results_are_not_comparable(self):
        old = parse_result(self._legacy_like_suite("v0.7.10"), SUITE)
        new = parse_result(suite_result(version="v0.8.0"), SUITE)
        self.assertIn("provenance", incomparable_reason(old, new))
        with self.assertRaises(ResultError):
            compare(old, new, noise=0.05)

    def test_previous_release_can_be_limited_to_one_provenance(self):
        results = [parse_result(self._legacy_like_suite("v0.7.10"), SUITE),
                   parse_result(suite_result(version="v0.7.9"), SUITE)]
        found = previous_release(results, "m5max-128gb", "qwen4-35b-a3b-nvfp4", "v0.8.0", provenance="suite")
        self.assertEqual(found.version, "v0.7.9")

    PROMPTS = ["code-cpp-spsc-ring", "code-cpp-lru-cache", "code-py-async-backoff", "code-rust-bst",
               "code-go-worker-pool"]

    def _code_pair(self, before, after, checked_before=None, checked_after=None):
        old, new = suite_result(version="v0.7.10"), suite_result(version="v0.8.0")
        old["runs"][1]["metrics"].update(compile_pass=before[0], compile_total=before[1])
        new["runs"][1]["metrics"].update(compile_pass=after[0], compile_total=after[1])
        old["runs"][1]["checked"] = checked_before or self.PROMPTS[:before[1]]
        new["runs"][1]["checked"] = checked_after or self.PROMPTS[:after[1]]
        deltas = compare(parse_result(old, SUITE), parse_result(new, SUITE), noise=0.05)
        return {d.metric: d for d in deltas if d.key[1] == "code"}

    def test_compile_scores_are_not_compared_when_coverage_differs(self):
        deltas = self._code_pair((5, 5), (4, 4))
        self.assertNotIn("compile_pass", deltas)
        self.assertNotIn("compile_total", deltas)

    def test_compile_scores_are_not_compared_across_different_prompts(self):
        deltas = self._code_pair((1, 1), (0, 1), checked_before=["code-py-async-backoff"],
                                 checked_after=["code-rust-bst"])
        self.assertNotIn("compile_pass", deltas)

    def test_compile_pass_is_compared_at_equal_coverage_and_total_never_is(self):
        deltas = self._code_pair((5, 5), (3, 5))
        self.assertTrue(deltas["compile_pass"].regression)
        self.assertNotIn("compile_total", deltas)


class CliTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.suite_path = str(REPO_ROOT / "bench" / "suite.toml")

    def tearDown(self):
        self._tmp.cleanup()

    def _run(self, *argv):
        out = io.StringIO()
        with redirect_stdout(out):
            code = main(["--suite", self.suite_path, "--root", str(self.root), *argv])
        return code, out.getvalue()

    def test_validate_succeeds_on_a_valid_store(self):
        write_result(self.root, SUITE, suite_result())
        code, out = self._run("validate")
        self.assertEqual(code, 0)
        self.assertIn("1 result", out)

    def test_validate_fails_on_a_broken_store(self):
        bad = self.root / "desktop" / "m5max-128gb" / "qwen4-35b-a3b-nvfp4" / "v0.8.0.json"
        bad.parent.mkdir(parents=True)
        bad.write_text("[]", encoding="utf-8")
        code, out = self._run("validate")
        self.assertEqual(code, 1)
        self.assertIn(str(bad), out)

    def test_compare_exits_non_zero_on_regression(self):
        write_result(self.root, SUITE, suite_result(version="v0.7.10"))
        worse = suite_result(version="v0.8.0")
        worse["runs"][0]["metrics"]["pure_decode_tok_s"] = 60.0
        write_result(self.root, SUITE, worse)
        code, out = self._run(
            "compare", "--box", "m5max-128gb", "--build", "qwen4-35b-a3b-nvfp4", "--version", "v0.8.0"
        )
        self.assertEqual(code, 1)
        self.assertIn("pure_decode_tok_s", out)
        self.assertIn("REGRESSION", out)

    def test_compare_exits_zero_without_regression(self):
        write_result(self.root, SUITE, suite_result(version="v0.7.10"))
        write_result(self.root, SUITE, suite_result(version="v0.8.0"))
        code, _ = self._run(
            "compare", "--box", "m5max-128gb", "--build", "qwen4-35b-a3b-nvfp4", "--version", "v0.8.0"
        )
        self.assertEqual(code, 0)

    def test_compare_rejects_invalid_noise_argument(self):
        write_result(self.root, SUITE, suite_result(version="v0.8.0"))
        for noise in ("nan", "-0.1", "fast"):
            with self.subTest(noise=noise):
                with self.assertRaises(SystemExit) as ctx, redirect_stdout(io.StringIO()):
                    with contextlib.redirect_stderr(io.StringIO()):
                        self._run(
                            "compare", "--box", "m5max-128gb", "--build", "qwen4-35b-a3b-nvfp4",
                            "--version", "v0.8.0", "--noise", noise,
                        )
                self.assertEqual(ctx.exception.code, 2)

    def test_compare_skips_an_older_legacy_result(self):
        legacy = suite_result(version="v0.7.10")
        legacy.update(provenance="legacy", source="hand-measured")
        legacy["runs"][0]["metrics"]["pure_decode_tok_s"] = 500.0
        write_result(self.root, SUITE, legacy)
        write_result(self.root, SUITE, suite_result(version="v0.8.0"))
        code, out = self._run(
            "compare", "--box", "m5max-128gb", "--build", "qwen4-35b-a3b-nvfp4", "--version", "v0.8.0"
        )
        self.assertEqual(code, 0)
        self.assertIn("no previous release", out)

    def test_compare_without_a_previous_release_says_so(self):
        write_result(self.root, SUITE, suite_result(version="v0.8.0"))
        code, out = self._run(
            "compare", "--box", "m5max-128gb", "--build", "qwen4-35b-a3b-nvfp4", "--version", "v0.8.0"
        )
        self.assertEqual(code, 0)
        self.assertIn("no previous release", out)


if __name__ == "__main__":
    unittest.main()
