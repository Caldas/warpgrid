"""Tests for the benchmark runner (bench/run.py) against a fake streaming server."""

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from bench.run import (
    RunError,
    Stream,
    aggregate,
    build_result,
    check_server_version,
    compile_check,
    extract_code,
    git_version,
    main,
    measure_step,
    median_metrics,
    NO_DRAFTER,
    merge_result,
    plan,
    recipe_env,
    run_mode,
    step_samples,
    stream_chat,
)
from bench.spec import Compiler, capacity, load_suite
from bench.store import load_store, parse_result
from bench.tests.fake_server import FakeServer

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_SUITE = Path(__file__).resolve().parent / "fixtures" / "render" / "suite.toml"
SUITE = load_suite(FIXTURE_SUITE)
PY = Compiler(lang="python", cmd=(sys.executable, "-m", "py_compile", "{src}"), suffix=".py")


class StreamChatTest(unittest.TestCase):
    def test_stream_reports_ttft_tokens_and_text(self):
        with FakeServer() as server:
            payload = {"model": "fake-model", "stream": True, "max_tokens": 5,
                       "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "Explain."}]}
            stream = stream_chat(server.url, payload, timeout=10)
        self.assertEqual(stream.completion_tokens, 5)
        self.assertGreater(stream.prompt_tokens, 0)
        self.assertGreater(stream.ttft_s, 0)
        self.assertGreaterEqual(stream.wall_s, stream.ttft_s)
        self.assertTrue(stream.text.startswith("Memory bandwidth"))

    def test_unreachable_server_raises_run_error(self):
        with self.assertRaises(RunError):
            stream_chat("http://127.0.0.1:9", {"messages": []}, timeout=2)


class AggregateTest(unittest.TestCase):
    def test_sse_wall_pure_decode_and_median_ttft(self):
        streams = [
            Stream(ttft_s=0.2, wall_s=1.0, prompt_tokens=10, completion_tokens=100, text=""),
            Stream(ttft_s=0.4, wall_s=1.5, prompt_tokens=10, completion_tokens=100, text=""),
            Stream(ttft_s=0.6, wall_s=2.0, prompt_tokens=10, completion_tokens=100, text=""),
        ]
        metrics = aggregate(streams, wall_s=2.0)
        self.assertAlmostEqual(metrics["sse_wall_tok_s"], 300 / 2.0)
        self.assertAlmostEqual(metrics["pure_decode_tok_s"], 300 / (2.0 - 0.4))
        self.assertAlmostEqual(metrics["median_ttft_ms"], 400.0)

    def test_single_request_reports_prefill_rate(self):
        streams = [Stream(ttft_s=0.5, wall_s=1.0, prompt_tokens=200, completion_tokens=50, text="")]
        self.assertAlmostEqual(aggregate(streams, wall_s=1.0)["prefill_tok_s"], 400.0)

    def test_concurrent_requests_do_not_report_prefill(self):
        streams = [Stream(0.5, 1.0, 200, 50, "")] * 2
        self.assertNotIn("prefill_tok_s", aggregate(streams, wall_s=1.0))

    def test_median_metrics_takes_the_median_of_each_metric(self):
        samples = [{"a": 1.0, "b": 10.0}, {"a": 3.0, "b": 30.0}, {"a": 2.0, "b": 20.0}]
        self.assertEqual(median_metrics(samples), {"a": 2.0, "b": 20.0})


class MeasureStepTest(unittest.TestCase):
    def test_requests_run_concurrently_with_unique_salts_and_fixed_sampling(self):
        with FakeServer(token_delay=0.003) as server:
            metrics = measure_step(server.url, "fake-model", ["Explain."], concurrency=4, max_tokens=8,
                                   sample=0, salt="t1", timeout=10)
            requests = list(server.requests)
            self.assertEqual(server.max_in_flight, 4)
        self.assertEqual(len(requests), 4)
        systems = [next(m["content"] for m in r["messages"] if m["role"] == "system") for r in requests]
        self.assertEqual(len(set(systems)), 4)
        for request in requests:
            self.assertEqual(request["temperature"], 0)
            self.assertTrue(request["stream"])
            self.assertEqual(request["max_tokens"], 8)
            self.assertFalse(request["chat_template_kwargs"]["enable_thinking"])
            self.assertEqual(request["reasoning_effort"], "none")
        self.assertGreater(metrics["sse_wall_tok_s"], 0)
        self.assertGreaterEqual(metrics["pure_decode_tok_s"], metrics["sse_wall_tok_s"])

    def test_prompts_rotate_across_requests_and_samples(self):
        with FakeServer() as server:
            measure_step(server.url, "m", ["A?", "B?", "C?"], concurrency=2, max_tokens=2, sample=0, salt="x",
                         timeout=10)
            measure_step(server.url, "m", ["A?", "B?", "C?"], concurrency=2, max_tokens=2, sample=1, salt="x",
                         timeout=10)
            users = sorted(next(m["content"] for m in r["messages"] if m["role"] == "user") for r in server.requests)
        self.assertEqual(users, ["A?", "A?", "B?", "C?"])

    def test_salts_differ_between_samples_and_steps(self):
        with FakeServer() as server:
            for sample in range(2):
                measure_step(server.url, "m", ["A?"], concurrency=2, max_tokens=2, sample=sample, salt="s",
                             timeout=10)
            systems = [next(m["content"] for m in r["messages"] if m["role"] == "system") for r in server.requests]
        self.assertEqual(len(set(systems)), 4)


class CodeCheckTest(unittest.TestCase):
    def test_extract_code_takes_the_first_fenced_block(self):
        text = "intro\n```python\nprint(1)\n```\nthen\n```python\nprint(2)\n```\n"
        self.assertEqual(extract_code(text), "print(1)\n")

    def test_extract_code_without_language_tag(self):
        self.assertEqual(extract_code("```\nx = 1\n```"), "x = 1\n")

    def test_extract_code_without_fence_uses_the_whole_reply(self):
        self.assertEqual(extract_code("x = 1\n"), "x = 1\n")

    def test_compile_check_passes_and_fails(self):
        self.assertTrue(compile_check(PY, "x = 1\n", timeout=30))
        self.assertFalse(compile_check(PY, "def broken(:\n", timeout=30))

    def test_missing_compiler_returns_none(self):
        missing = Compiler(lang="zz", cmd=("definitely-not-a-compiler-xyz", "{src}"), suffix=".zz")
        self.assertIsNone(compile_check(missing, "x", timeout=5))

    def test_tmp_placeholder_is_a_scratch_directory(self):
        probe = Compiler(lang="py", cmd=(sys.executable, "-c", "import os,sys; sys.exit(0 if os.path.isdir(sys.argv[1]) "
                                         "and os.path.isfile(sys.argv[2]) else 1)", "{tmp}", "{src}"), suffix=".py")
        self.assertTrue(compile_check(probe, "x = 1\n", timeout=30))


class RecipeEnvTest(unittest.TestCase):
    def test_plain_modes_disable_speculative_decoding(self):
        env = recipe_env("fast-fp8", port=9001, max_slots=8, max_seq_len=4096,
                         base_env={"PATH": "/bin", "DFLASH2_DIR": "/somewhere"})
        self.assertEqual(env["MODE"], "fast-fp8")
        self.assertEqual(env["DFLASH2_DIR"], NO_DRAFTER)
        self.assertFalse(Path(NO_DRAFTER).exists())
        self.assertEqual(env["PORT"], "9001")
        self.assertEqual(env["MAX_SLOTS"], "8")
        self.assertEqual(env["MAX_SEQ_LEN"], "4096")
        self.assertEqual(env["PATH"], "/bin")

    def test_dflash2_mode_keeps_the_drafter_and_runs_lossless(self):
        with tempfile.TemporaryDirectory() as drafter:
            env = recipe_env("dflash2", port=1, max_slots=1, max_seq_len=2048, base_env={"DFLASH2_DIR": drafter})
        self.assertEqual(env["MODE"], "lossless")
        self.assertEqual(env["DFLASH2_DIR"], drafter)

    def test_dflash2_mode_without_a_drafter_is_refused(self):
        for base in ({}, {"DFLASH2_DIR": ""}, {"DFLASH2_DIR": "/nonexistent/drafter"}):
            with self.subTest(base=base):
                with self.assertRaises(RunError):
                    recipe_env("dflash2", port=1, max_slots=1, max_seq_len=2048, base_env=base)


STUB = "#!/bin/sh\nfor a in \"$@\"; do printf '%s\\n' \"$a\"; done\n"


class RealRecipeTest(unittest.TestCase):
    """Runs every recipe of the committed suite with a stub binary and checks the arguments it passes."""

    def _args(self, recipe: str, env: dict) -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "warpgrid"
            stub.write_text(STUB)
            stub.chmod(0o755)
            model = Path(tmp) / "model"
            model.mkdir()
            (model / "warpgrid_quant.json").write_text("{}")
            for default_drafter in ("Qwen4-35B-A3B-Dflash2", "Inkling-2-Mini-DFlash2"):
                (Path(tmp) / default_drafter).mkdir()
            env = dict(env, WARPGRID_BIN=str(stub), MODEL_DIR=str(model), PATH=os.environ["PATH"], HOME=tmp)
            done = subprocess.run(["bash", str(REPO_ROOT / recipe)], cwd=tmp, env=env, capture_output=True,
                                  text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        return done.stdout.splitlines()

    def test_every_recipe_launches_exactly_the_requested_mode(self):
        suite = load_suite(REPO_ROOT / "bench" / "suite.toml")
        checked = 0
        with tempfile.TemporaryDirectory() as drafter:
            for box in suite.boxes.values():
                for build_id, recipe in box.recipes.items():
                    for mode in suite.box_modes(box.id, build_id):
                        with self.subTest(box=box.id, build=build_id, mode=mode):
                            env = recipe_env(mode, port=18999, max_slots=8, max_seq_len=4096,
                                             base_env={"DFLASH2_DIR": drafter, "TP_RANK": "0"})
                            args = self._args(recipe, env)
                            self.assertEqual("--dflash2" in args, mode == "dflash2")
                            self.assertEqual("--fast-fp8" in args, mode == "fast-fp8")
                            self.assertEqual("--kv-int4" in args, mode == "kv-int4")
                            self.assertEqual(args[args.index("--port") + 1], "18999")
                            self.assertEqual(args[args.index("--max-slots") + 1], "8")
                            self.assertEqual(args[args.index("--max-seq-len") + 1], "4096")
                            checked += 1
        self.assertGreater(checked, 20)


class StreamIntegrityTest(unittest.TestCase):
    PAYLOAD = {"model": "m", "stream": True, "max_tokens": 4,
               "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "Explain."}]}

    def test_stream_without_done_is_refused(self):
        with FakeServer(omit_done=True) as server:
            with self.assertRaises(RunError):
                stream_chat(server.url, self.PAYLOAD, timeout=10)

    def test_stream_without_usage_is_refused(self):
        with FakeServer(omit_usage=True) as server:
            with self.assertRaises(RunError):
                stream_chat(server.url, self.PAYLOAD, timeout=10)

    def test_error_event_is_refused(self):
        with FakeServer(error_event=True) as server:
            with self.assertRaises(RunError) as ctx:
                stream_chat(server.url, self.PAYLOAD, timeout=10)
        self.assertIn("out of KV blocks", str(ctx.exception))

    def test_total_deadline_applies_while_tokens_keep_arriving(self):
        with FakeServer(token_delay=0.2) as server:
            payload = dict(self.PAYLOAD, max_tokens=40)
            started = time.perf_counter()
            with self.assertRaises(RunError):
                stream_chat(server.url, payload, timeout=0.5)
        self.assertLess(time.perf_counter() - started, 3.0)


    def test_total_deadline_interrupts_a_line_that_never_ends(self):
        with FakeServer(trickle_s=6.0) as server:
            started = time.perf_counter()
            with self.assertRaises(RunError) as ctx:
                stream_chat(server.url, self.PAYLOAD, timeout=0.5)
            elapsed = time.perf_counter() - started
        self.assertIn("deadline", str(ctx.exception))
        self.assertLess(elapsed, 2.0)

    def test_total_deadline_interrupts_trickled_headers(self):
        with FakeServer(trickle_s=6.0, trickle_headers=True) as server:
            started = time.perf_counter()
            with self.assertRaises(RunError) as ctx:
                stream_chat(server.url, self.PAYLOAD, timeout=0.5)
            elapsed = time.perf_counter() - started
        self.assertIn("deadline", str(ctx.exception))
        self.assertLess(elapsed, 2.0)

    def test_chunked_response_is_refused(self):
        with FakeServer(chunked=True) as server:
            with self.assertRaises(RunError) as ctx:
                stream_chat(server.url, self.PAYLOAD, timeout=5)
        self.assertIn("chunked", str(ctx.exception))

    def test_non_200_response_is_refused(self):
        with FakeServer() as server:
            with self.assertRaises(RunError) as ctx:
                stream_chat(server.url + "/missing", self.PAYLOAD, timeout=5)
        self.assertIn("HTTP", str(ctx.exception))

class PlanTest(unittest.TestCase):
    def test_one_server_is_sized_for_the_longest_workload(self):
        suite = load_suite(REPO_ROOT / "bench" / "suite.toml")
        server_len, steps = plan(suite, "m5max-64gb", "qwen4-35b-a3b-nvfp4")
        self.assertEqual(server_len, 4096)
        cap = capacity(suite, "m5max-64gb", "qwen4-35b-a3b-nvfp4", max_seq_len=4096)
        for _, ladder in steps:
            self.assertLessEqual(max(ladder), cap.max_slots)
        self.assertEqual(dict(steps)["prose"], (1, 8))

    def test_mode_the_box_does_not_run_is_refused(self):
        suite = load_suite(REPO_ROOT / "bench" / "suite.toml")
        with self.assertRaises(RunError) as ctx:
            run_mode(suite, "macmini-m4-16gb", "inkling-2-mini-q3", "lossless", "http://127.0.0.1:9",
                     samples=1, timeout=1, compile_timeout=1)
        self.assertIn("is not a mode macmini-m4-16gb runs", str(ctx.exception))


class ServerVersionTest(unittest.TestCase):
    def test_matching_version_passes(self):
        with FakeServer(version="v0.8.0") as server:
            check_server_version(server.url, "v0.8.0", timeout=5)

    def test_other_version_is_refused(self):
        with FakeServer(version="v0.7.5-3-gabc1234-dirty") as server:
            with self.assertRaises(RunError) as ctx:
                check_server_version(server.url, "v0.8.0", timeout=5)
        self.assertIn("v0.7.5-3-gabc1234-dirty", str(ctx.exception))

    def test_server_without_a_version_is_refused(self):
        with FakeServer(version=None) as server:
            with self.assertRaises(RunError):
                check_server_version(server.url, "v0.8.0", timeout=5)


class SamplingTest(unittest.TestCase):
    def test_every_step_covers_every_prompt(self):
        self.assertEqual(step_samples(4, 1, 1), 4)
        self.assertEqual(step_samples(4, 1, 6), 6)
        self.assertEqual(step_samples(5, 2, 1), 3)
        self.assertEqual(step_samples(4, 8, 3), 3)

    def test_runs_record_their_sampling_shape(self):
        with FakeServer() as server:
            runs, _ = run_mode(SUITE, "small-box", "tiny-q4", "lossless", server.url, samples=2, timeout=10,
                               compile_timeout=60)
        for run in runs:
            c = run["concurrency"]
            self.assertEqual(run["shape"], {"samples": 2, "requests": 2 * c, "prompts": 1})

    def test_edited_corpus_is_refused_before_any_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "suite"
            shutil.copytree(FIXTURE_SUITE.parent, copy)
            prompt = copy / "corpus" / "p1.txt"
            prompt.write_text(prompt.read_text() + "Edited.\n")
            suite = load_suite(copy / "suite.toml")
            with FakeServer() as server:
                with self.assertRaises(RunError) as ctx:
                    run_mode(suite, "small-box", "tiny-q4", "lossless", server.url, samples=1, timeout=10,
                             compile_timeout=60)
                self.assertEqual(server.requests, [])
        self.assertIn("p1", str(ctx.exception))


class GitVersionTest(unittest.TestCase):
    def _git(self, outputs):
        def run(args):
            return outputs[args[0]]
        return run

    def test_clean_tree_gives_version_and_commit(self):
        version, commit = git_version(self._git({"describe": "v0.8.0-3-gabc1234", "rev-parse": "abc1234"}))
        self.assertEqual((version, commit), ("v0.8.0-3-gabc1234", "abc1234"))

    def test_dirty_tree_is_refused(self):
        with self.assertRaises(RunError) as ctx:
            git_version(self._git({"describe": "v0.8.0-dirty", "rev-parse": "abc1234"}))
        self.assertIn("dirty", str(ctx.exception))

    def test_untagged_tree_is_refused(self):
        with self.assertRaises(RunError):
            git_version(self._git({"describe": "abc1234", "rev-parse": "abc1234"}))


class RunModeTest(unittest.TestCase):
    def test_runs_every_tier_workload_over_the_capped_ladder_with_compile_check(self):
        with FakeServer() as server:
            runs, notes = run_mode(SUITE, "small-box", "tiny-q4", "lossless", server.url, samples=2, timeout=10,
                                   compile_timeout=60)
        keys = [(r["workload"], r["concurrency"]) for r in runs]
        self.assertEqual(keys, [("prose", 1), ("prose", 8), ("code", 1), ("code", 8)])
        for run in runs:
            self.assertEqual((run["mode"], run["method"]), ("lossless", "sse"))
        code_c1 = runs[2]["metrics"]
        if shutil.which("c++"):
            self.assertEqual((code_c1["compile_pass"], code_c1["compile_total"]), (1, 1))
            self.assertEqual(runs[2]["checked"], ["c1"])
        else:
            self.assertNotIn("compile_pass", code_c1)
            self.assertTrue(any("cpp" in n for n in notes))
        self.assertNotIn("compile_pass", runs[3]["metrics"])
        self.assertIn("prefill_tok_s", runs[0]["metrics"])

    def test_broken_code_counts_as_a_failed_compile(self):
        if not shutil.which("c++"):
            self.skipTest("no C++ compiler")
        with FakeServer(broken_code=True) as server:
            runs, _ = run_mode(SUITE, "small-box", "tiny-q4", "lossless", server.url, samples=1, timeout=10,
                               compile_timeout=60)
        code_c1 = next(r for r in runs if r["workload"] == "code" and r["concurrency"] == 1)["metrics"]
        self.assertEqual((code_c1["compile_pass"], code_c1["compile_total"]), (0, 1))

    def test_unknown_mode_is_refused(self):
        with self.assertRaises(RunError):
            run_mode(SUITE, "small-box", "tiny-q4", "turbo", "http://127.0.0.1:9", samples=1, timeout=1,
                     compile_timeout=1)

    def test_build_that_does_not_fit_is_refused(self):
        with self.assertRaises(RunError):
            run_mode(SUITE, "small-box", "big-bf16", "lossless", "http://127.0.0.1:9", samples=1, timeout=1,
                     compile_timeout=1)


class ResultAssemblyTest(unittest.TestCase):
    RUNS = [{"mode": "lossless", "workload": "prose", "method": "sse", "concurrency": 1,
             "metrics": {"sse_wall_tok_s": 10.0, "pure_decode_tok_s": 12.0, "median_ttft_ms": 5.0}}]

    def test_built_result_is_a_valid_suite_result(self):
        data = build_result(SUITE, "small-box", "tiny-q4", "v0.8.0", "abc1234", "2026-12-07", self.RUNS, ["n"])
        result = parse_result(data, SUITE)
        self.assertEqual(result.provenance, "suite")
        self.assertEqual(result.notes, ("n",))

    def test_merge_replaces_matching_runs_and_keeps_others(self):
        old = build_result(SUITE, "small-box", "tiny-q4", "v0.8.0", "abc1234", "2026-12-06", [
            dict(self.RUNS[0], metrics={"pure_decode_tok_s": 1.0}),
            dict(self.RUNS[0], mode="fast", metrics={"pure_decode_tok_s": 2.0}),
        ], ["old"])
        new = build_result(SUITE, "small-box", "tiny-q4", "v0.8.0", "abc1234", "2026-12-07", self.RUNS, ["new"])
        merged = merge_result(old, new)
        by_mode = {r["mode"]: r for r in merged["runs"]}
        self.assertEqual(by_mode["lossless"]["metrics"]["pure_decode_tok_s"], 12.0)
        self.assertEqual(by_mode["fast"]["metrics"]["pure_decode_tok_s"], 2.0)
        self.assertEqual(merged["measured_at"], "2026-12-07")
        self.assertEqual(merged["notes"], ["new", "old"])
        parse_result(merged, SUITE)

    def test_merge_refuses_a_different_suite_identity_or_provenance(self):
        old = build_result(SUITE, "small-box", "tiny-q4", "v0.8.0", "abc1234", "2026-12-06", self.RUNS, [])
        for field, value in (("suite_version", 2), ("corpus_digest", "0" * 64), ("provenance", "legacy")):
            with self.subTest(field=field):
                new = build_result(SUITE, "small-box", "tiny-q4", "v0.8.0", "abc1234", "2026-12-07", self.RUNS, [])
                new[field] = value
                with self.assertRaises(RunError):
                    merge_result(old, new)

    def test_merge_refuses_a_different_commit(self):
        old = build_result(SUITE, "small-box", "tiny-q4", "v0.8.0", "abc1234", "2026-12-06", self.RUNS, [])
        new = build_result(SUITE, "small-box", "tiny-q4", "v0.8.0", "def5678", "2026-12-07", self.RUNS, [])
        with self.assertRaises(RunError):
            merge_result(old, new)


class MainTest(unittest.TestCase):
    def test_attach_run_writes_a_valid_result_file(self):
        with tempfile.TemporaryDirectory() as tmp, FakeServer() as server:
            root = Path(tmp) / "results"
            with contextlib.redirect_stdout(io.StringIO()):
                code = main([
                "--suite", str(FIXTURE_SUITE), "--root", str(root), "--box", "small-box", "--build", "tiny-q4",
                "--mode", "lossless", "--attach", server.url, "--samples", "1",
                "--version", "v0.8.0", "--commit", "abc1234", "--measured-at", "2026-12-07",
            ])
            self.assertEqual(code, 0)
            results = load_store(root, SUITE)
            self.assertEqual([(r.box, r.build, r.version) for r in results], [("small-box", "tiny-q4", "v0.8.0")])
            path = root / "mini" / "small-box" / "tiny-q4" / "v0.8.0.json"
            self.assertEqual(json.loads(path.read_text())["provenance"], "suite")

    def test_attach_to_a_server_of_another_version_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp, FakeServer(version="v0.7.5") as server:
            root = Path(tmp) / "results"
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main([
                    "--suite", str(FIXTURE_SUITE), "--root", str(root), "--box", "small-box", "--build", "tiny-q4",
                    "--mode", "lossless", "--attach", server.url, "--samples", "1",
                    "--version", "v0.8.0", "--commit", "abc1234", "--measured-at", "2026-12-07",
                ])
            self.assertEqual(code, 1)
            self.assertIn("v0.7.5", out.getvalue())
            self.assertFalse(root.exists())
            self.assertEqual(server.requests, [])

    def test_attach_with_several_modes_is_refused(self):
        with contextlib.redirect_stdout(io.StringIO()):
            code = main(["--suite", str(FIXTURE_SUITE), "--box", "small-box", "--build", "tiny-q4",
                         "--mode", "lossless", "--mode", "fast", "--attach", "http://127.0.0.1:9",
                         "--version", "v0.8.0", "--commit", "abc1234"])
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
