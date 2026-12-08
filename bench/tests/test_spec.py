"""Tests for the benchmark suite specification (bench/suite.toml)."""

import dataclasses
import hashlib
import tempfile
import textwrap
import unittest
from pathlib import Path

from bench.spec import (
    GIB,
    SpecError,
    capacity,
    corpus_digest,
    load_suite,
    server_capacity,
    verify_corpus,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SUITE_PATH = REPO_ROOT / "bench" / "suite.toml"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


PROSE_TEXT = "Explain why memory bandwidth bounds decode speed.\n"
CODE_TEXT = "Write a C++20 function that reverses a string.\n"


def _digest(*hashes: str) -> str:
    return hashlib.sha256("\n".join(sorted(hashes)).encode("utf-8")).hexdigest()


def _minimal_digest() -> str:
    """Digest of the minimal suite: prompts, workloads, compilers and the ladder."""
    return _digest(
        "p1:prose:-:" + _sha(PROSE_TEXT),
        "c1:code:cpp:" + _sha(CODE_TEXT),
        "workload:prose_short:prose:p1:128:2048",
        "workload:code_short:code:c1:256:2048",
        'compiler:cpp:["c++", "-std=c++20", "-fsyntax-only", "{src}"]:.cpp',
        "ladder:1,8,32",
    )


def _minimal_toml(**overrides: str) -> str:
    """Return a small valid suite; keyword overrides replace whole sections."""
    sections = {
        "suite": textwrap.dedent(
            f"""
            [suite]
            version = 2
            ladder = [1, 8, 32]

            [[suite.history]]
            version = 1
            corpus_digest = "0000"

            [[suite.history]]
            version = 2
            corpus_digest = "{_minimal_digest()}"
            """
        ),
        "tiers": textwrap.dedent(
            """
            [[tier]]
            id = "mini"
            title = "Mini"
            workloads = ["prose_short"]

            [[tier]]
            id = "desktop"
            title = "Desktop"
            workloads = ["prose_short", "code_short"]
            """
        ),
        "builds": textwrap.dedent(
            """
            [[build]]
            id = "m-nvfp4"
            model = "M"
            quant = "NVFP4"
            weights_gib = 10.0
            kv_bytes_per_token = 1024
            state_bytes_per_slot = 0
            modes = ["lossless"]
            """
        ),
        "boxes": textwrap.dedent(
            """
            [[box]]
            id = "box-a"
            tier = "desktop"
            title = "Box A"
            chip = "Chip"
            backend = "metal"
            memory_gib = 32
            usable_gib = 24
            nodes = 1
            status = "measured"
            builds = ["m-nvfp4"]

            [[box]]
            id = "box-b"
            tier = "mini"
            title = "Box B pair"
            chip = "Chip"
            backend = "rocm"
            memory_gib = 16
            usable_gib = 12
            nodes = 2
            status = "planned"
            builds = ["m-nvfp4"]
            """
        ),
        "corpus": textwrap.dedent(
            f"""
            [[corpus]]
            id = "p1"
            kind = "prose"
            path = "corpus/prose/p1.txt"
            sha256 = "{_sha(PROSE_TEXT)}"

            [[corpus]]
            id = "c1"
            kind = "code"
            lang = "cpp"
            path = "corpus/code/c1.txt"
            sha256 = "{_sha(CODE_TEXT)}"
            """
        ),
        "workloads": textwrap.dedent(
            """
            [[workload]]
            id = "prose_short"
            kind = "prose"
            prompts = ["p1"]
            max_tokens = 128
            max_seq_len = 2048

            [[workload]]
            id = "code_short"
            kind = "code"
            prompts = ["c1"]
            max_tokens = 256
            max_seq_len = 2048
            """
        ),
        "compilers": textwrap.dedent(
            """
            [compiler.cpp]
            cmd = ["c++", "-std=c++20", "-fsyntax-only", "{src}"]
            suffix = ".cpp"
            """
        ),
    }
    sections.update(overrides)
    return "\n".join(sections.values())


class _TempSuite:
    """Writes a suite.toml plus its corpus files into a temporary directory."""

    def __init__(self, toml_text: str, prose: str = PROSE_TEXT, code: str = CODE_TEXT):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        (self.dir / "corpus" / "prose").mkdir(parents=True)
        (self.dir / "corpus" / "code").mkdir(parents=True)
        (self.dir / "corpus" / "prose" / "p1.txt").write_text(prose, encoding="utf-8")
        (self.dir / "corpus" / "code" / "c1.txt").write_text(code, encoding="utf-8")
        self.path = self.dir / "suite.toml"
        self.path.write_text(toml_text, encoding="utf-8")

    def __enter__(self) -> "_TempSuite":
        return self

    def __exit__(self, *exc) -> None:
        self._tmp.cleanup()


class LoadMinimalSuiteTest(unittest.TestCase):
    def test_minimal_suite_loads_with_all_sections(self):
        with _TempSuite(_minimal_toml()) as ts:
            suite = load_suite(ts.path)
        self.assertEqual(suite.version, 2)
        self.assertEqual(suite.ladder, (1, 8, 32))
        self.assertEqual([t.id for t in suite.tiers], ["mini", "desktop"])
        self.assertEqual(suite.tiers[1].workloads, ("prose_short", "code_short"))
        self.assertEqual(set(suite.boxes), {"box-a", "box-b"})
        box = suite.boxes["box-a"]
        self.assertEqual(box.tier, "desktop")
        self.assertEqual(box.usable_gib, 24)
        self.assertIsNone(box.bandwidth_gbs)
        self.assertEqual(box.builds, ("m-nvfp4",))
        self.assertEqual(suite.builds["m-nvfp4"].resident_gib, 10.0)
        self.assertEqual(suite.corpus["c1"].lang, "cpp")
        self.assertIsNone(suite.corpus["p1"].lang)
        self.assertEqual(suite.workloads["code_short"].prompts, ("c1",))
        self.assertEqual(suite.compilers["cpp"].suffix, ".cpp")

    def test_corpus_paths_resolve_against_suite_directory(self):
        with _TempSuite(_minimal_toml()) as ts:
            suite = load_suite(ts.path)
            self.assertEqual(suite.corpus["p1"].abspath, ts.dir / "corpus" / "prose" / "p1.txt")
            self.assertEqual(suite.corpus["p1"].text(), PROSE_TEXT)

    def test_boxes_by_tier_keeps_tier_order_and_box_order(self):
        with _TempSuite(_minimal_toml()) as ts:
            suite = load_suite(ts.path)
        grouped = suite.boxes_by_tier()
        self.assertEqual(list(grouped), ["mini", "desktop"])
        self.assertEqual([b.id for b in grouped["desktop"]], ["box-a"])


class ValidationTest(unittest.TestCase):
    def assertSpecError(self, toml_text: str, fragment: str):
        with _TempSuite(toml_text) as ts:
            with self.assertRaises(SpecError) as ctx:
                load_suite(ts.path)
        self.assertIn(fragment, str(ctx.exception))

    def test_box_with_unknown_tier_is_rejected(self):
        boxes = _minimal_toml().replace('tier = "mini"', 'tier = "nowhere"')
        self.assertSpecError(boxes, "nowhere")

    def test_box_with_unknown_build_is_rejected(self):
        bad = _minimal_toml().replace('builds = ["m-nvfp4"]\n\n[[box]]', 'builds = ["ghost"]\n\n[[box]]')
        self.assertSpecError(bad, "ghost")

    def test_duplicate_box_ids_are_rejected(self):
        bad = _minimal_toml().replace('id = "box-b"', 'id = "box-a"')
        self.assertSpecError(bad, "box-a")

    def test_unknown_box_status_is_rejected(self):
        bad = _minimal_toml().replace('status = "planned"', 'status = "someday"')
        self.assertSpecError(bad, "someday")

    def test_usable_memory_above_installed_memory_is_rejected(self):
        bad = _minimal_toml().replace("usable_gib = 24", "usable_gib = 40")
        self.assertSpecError(bad, "box-a")

    def test_cluster_usable_memory_counts_every_node(self):
        ok = _minimal_toml().replace("usable_gib = 12", "usable_gib = 28")
        with _TempSuite(ok) as ts:
            self.assertEqual(load_suite(ts.path).boxes["box-b"].usable_gib, 28)

    def test_ladder_must_be_strictly_increasing_and_positive(self):
        for ladder in ("[8, 1]", "[0, 8]", "[1, 1]", "[]"):
            with self.subTest(ladder=ladder):
                bad = _minimal_toml().replace("ladder = [1, 8, 32]", f"ladder = {ladder}")
                self.assertSpecError(bad, "ladder")

    def test_tier_with_unknown_workload_is_rejected(self):
        bad = _minimal_toml().replace('workloads = ["prose_short"]', 'workloads = ["mystery"]')
        self.assertSpecError(bad, "mystery")

    def test_workload_with_unknown_prompt_is_rejected(self):
        bad = _minimal_toml().replace('prompts = ["p1"]', 'prompts = ["p9"]')
        self.assertSpecError(bad, "p9")

    def test_code_workload_cannot_use_prose_prompt(self):
        bad = _minimal_toml().replace('prompts = ["c1"]', 'prompts = ["p1"]')
        self.assertSpecError(bad, "p1")

    def test_code_prompt_language_needs_a_compiler(self):
        bad = _minimal_toml().replace('lang = "cpp"', 'lang = "cobol"')
        self.assertSpecError(bad, "cobol")

    def test_compiler_command_must_take_the_source_placeholder(self):
        bad = _minimal_toml().replace('"-fsyntax-only", "{src}"', '"-fsyntax-only"')
        self.assertSpecError(bad, "{src}")

    def test_history_must_end_at_current_version(self):
        bad = _minimal_toml().replace("version = 2\nladder", "version = 3\nladder")
        self.assertSpecError(bad, "version")

    def test_history_versions_must_increase(self):
        bad = _minimal_toml().replace("version = 1\n", "version = 2\n", 1)
        self.assertSpecError(bad, "history")

    def test_corpus_change_without_new_version_is_rejected(self):
        """Re-hashing an edited prompt without a new history entry must fail."""
        edited = "Explain why memory bandwidth bounds decode speed, briefly.\n"
        text = _minimal_toml().replace(_sha(PROSE_TEXT), _sha(edited))
        with _TempSuite(text, prose=edited) as ts:
            with self.assertRaises(SpecError) as ctx:
                load_suite(ts.path)
        self.assertIn("corpus_digest", str(ctx.exception))

    def test_negative_or_inconsistent_build_memory_is_rejected(self):
        for old, new in (
            ("kv_bytes_per_token = 1024", "kv_bytes_per_token = -1"),
            ("state_bytes_per_slot = 0", "state_bytes_per_slot = -1073741824"),
            ("weights_gib = 10.0", "weights_gib = 10.0\nresident_gib = -2.0"),
            ("weights_gib = 10.0", "weights_gib = 10.0\nresident_gib = 12.0"),
            ("weights_gib = 10.0", "weights_gib = 0"),
        ):
            with self.subTest(new=new):
                self.assertSpecError(_minimal_toml().replace(old, new), "m-nvfp4")

    def test_non_positive_box_numbers_are_rejected(self):
        for old, new in (
            ("memory_gib = 32", "memory_gib = -32"),
            ("usable_gib = 24", "usable_gib = 0"),
            ("usable_gib = 24", "usable_gib = 24\nbandwidth_gbs = -5.0"),
        ):
            with self.subTest(new=new):
                self.assertSpecError(_minimal_toml().replace(old, new), "box-a")

    def test_non_positive_workload_lengths_are_rejected(self):
        for old, new in (("max_tokens = 128", "max_tokens = 0"), ("max_seq_len = 2048", "max_seq_len = -1")):
            with self.subTest(new=new):
                self.assertSpecError(_minimal_toml().replace(old, new, 1), "prose_short")

    def test_box_modes_must_be_a_subset_of_the_build_modes(self):
        ok = _minimal_toml().replace('builds = ["m-nvfp4"]\n\n[[box]]', 'builds = ["m-nvfp4"]\nmodes = { "m-nvfp4" = ["lossless"] }\n\n[[box]]')
        with _TempSuite(ok) as ts:
            suite = load_suite(ts.path)
        self.assertEqual(suite.box_modes("box-a", "m-nvfp4"), ("lossless",))
        self.assertEqual(suite.box_modes("box-b", "m-nvfp4"), ("lossless",))
        for modes in ('["turbo"]', "[]", '"lossless"'):
            with self.subTest(modes=modes):
                bad = _minimal_toml().replace(
                    'builds = ["m-nvfp4"]\n\n[[box]]', f'builds = ["m-nvfp4"]\nmodes = {{ "m-nvfp4" = {modes} }}\n\n[[box]]'
                )
                self.assertSpecError(bad, "modes")

    def test_box_modes_for_an_unlisted_build_are_rejected(self):
        bad = _minimal_toml().replace('builds = ["m-nvfp4"]\n\n[[box]]', 'builds = ["m-nvfp4"]\nmodes = { "ghost" = ["lossless"] }\n\n[[box]]')
        self.assertSpecError(bad, "ghost")

    def test_missing_section_is_rejected(self):
        self.assertSpecError(_minimal_toml(compilers=""), "compiler")


class CorpusTest(unittest.TestCase):
    def test_verify_corpus_reports_nothing_when_files_match(self):
        with _TempSuite(_minimal_toml()) as ts:
            suite = load_suite(ts.path)
            self.assertEqual(verify_corpus(suite), [])

    def test_verify_corpus_names_the_edited_file(self):
        with _TempSuite(_minimal_toml()) as ts:
            suite = load_suite(ts.path)
            (ts.dir / "corpus" / "code" / "c1.txt").write_text("tampered\n", encoding="utf-8")
            problems = verify_corpus(suite)
        self.assertEqual(len(problems), 1)
        self.assertIn("c1", problems[0])

    def test_verify_corpus_names_a_missing_file(self):
        with _TempSuite(_minimal_toml()) as ts:
            suite = load_suite(ts.path)
            (ts.dir / "corpus" / "prose" / "p1.txt").unlink()
            problems = verify_corpus(suite)
        self.assertEqual(len(problems), 1)
        self.assertIn("p1", problems[0])

    def test_suite_digest_binds_prompts_workloads_compilers_and_ladder(self):
        with _TempSuite(_minimal_toml()) as ts:
            suite = load_suite(ts.path)
        self.assertEqual(corpus_digest(suite), _minimal_digest())

    def test_workload_compiler_or_ladder_change_needs_a_new_version(self):
        for old, new in (
            ("max_tokens = 128", "max_tokens = 8192"),
            ("max_seq_len = 2048\n\n[[workload]]", "max_seq_len = 4096\n\n[[workload]]"),
            ('"-fsyntax-only", "{src}"', '"-fsyntax-only", "-w", "{src}"'),
            ("ladder = [1, 8, 32]", "ladder = [1, 4, 32]"),
        ):
            with self.subTest(change=new):
                text = _minimal_toml()
                self.assertIn(old, text)
                with _TempSuite(text.replace(old, new, 1)) as ts:
                    with self.assertRaises(SpecError) as ctx:
                        load_suite(ts.path)
                self.assertIn("corpus_digest", str(ctx.exception))

    def test_prompt_kind_or_language_change_changes_the_digest(self):
        with _TempSuite(_minimal_toml()) as ts:
            suite = load_suite(ts.path)
        base = corpus_digest(suite)
        for field, value in (("lang", "python"), ("kind", "prose")):
            with self.subTest(field=field):
                item = dataclasses.replace(suite.corpus["c1"], **{field: value})
                changed = dataclasses.replace(suite, corpus=dict(suite.corpus, c1=item))
                self.assertNotEqual(corpus_digest(changed), base)

    def test_swapping_prompt_contents_needs_a_new_version(self):
        """Exchanging two prompts' files and hashes must not pass under the same digest."""
        with _TempSuite(_minimal_toml()) as ts:
            self.assertEqual(verify_corpus(load_suite(ts.path)), [])
        swapped = (
            _minimal_toml()
            .replace(f'sha256 = "{_sha(PROSE_TEXT)}"', 'sha256 = "SWAP"')
            .replace(f'sha256 = "{_sha(CODE_TEXT)}"', f'sha256 = "{_sha(PROSE_TEXT)}"')
            .replace('sha256 = "SWAP"', f'sha256 = "{_sha(CODE_TEXT)}"')
        )
        with _TempSuite(swapped, prose=CODE_TEXT, code=PROSE_TEXT) as ts:
            with self.assertRaises(SpecError) as ctx:
                load_suite(ts.path)
        self.assertIn("corpus_digest", str(ctx.exception))


class CapacityTest(unittest.TestCase):
    def _suite(self, **replacements: str):
        text = _minimal_toml()
        for old, new in replacements.items():
            text = text.replace(old, new)
        with _TempSuite(text) as ts:
            return load_suite(ts.path)

    def test_slots_are_kv_budget_divided_by_per_slot_bytes(self):
        suite = self._suite()
        cap = capacity(suite, "box-a", "m-nvfp4", max_seq_len=2048)
        per_slot = 1024 * 2048
        self.assertTrue(cap.fits)
        self.assertEqual(cap.max_slots, int((24 - 10) * GIB // per_slot))
        self.assertEqual(cap.ladder, (1, 8, 32))

    def test_ladder_is_capped_by_max_slots(self):
        suite = self._suite(**{"kv_bytes_per_token = 1024": "kv_bytes_per_token = 1048576"})
        cap = capacity(suite, "box-a", "m-nvfp4", max_seq_len=1024)
        self.assertEqual(cap.max_slots, 14)
        self.assertEqual(cap.ladder, (1, 8))

    def test_per_slot_state_counts_against_the_budget(self):
        suite = self._suite(
            **{
                "kv_bytes_per_token = 1024": "kv_bytes_per_token = 0",
                "state_bytes_per_slot = 0": f"state_bytes_per_slot = {GIB}",
            }
        )
        self.assertEqual(capacity(suite, "box-a", "m-nvfp4", max_seq_len=4096).max_slots, 14)

    def test_weights_larger_than_usable_memory_do_not_fit(self):
        suite = self._suite(**{"weights_gib = 10.0": "weights_gib = 30.0"})
        cap = capacity(suite, "box-a", "m-nvfp4", max_seq_len=2048)
        self.assertFalse(cap.fits)
        self.assertEqual(cap.max_slots, 0)
        self.assertEqual(cap.ladder, ())

    def test_resident_gib_lets_an_offloading_build_fit(self):
        suite = self._suite(**{"weights_gib = 10.0": "weights_gib = 30.0\nresident_gib = 9.0"})
        cap = capacity(suite, "box-a", "m-nvfp4", max_seq_len=2048)
        self.assertTrue(cap.fits)
        self.assertEqual(cap.max_slots, int((24 - 9) * GIB // (1024 * 2048)))

    def test_context_too_long_for_one_slot_does_not_fit(self):
        suite = self._suite()
        cap = capacity(suite, "box-a", "m-nvfp4", max_seq_len=16 * 1024 * 1024)
        self.assertFalse(cap.fits)

    def test_capacity_rejects_non_positive_sequence_length(self):
        suite = self._suite()
        with self.assertRaises(SpecError):
            capacity(suite, "box-a", "m-nvfp4", max_seq_len=0)

    def test_capacity_rejects_a_build_the_box_does_not_list(self):
        suite = self._suite()
        with self.assertRaises(SpecError):
            capacity(suite, "box-a", "nope", max_seq_len=2048)


class RealSuiteTest(unittest.TestCase):
    """Checks on the committed bench/suite.toml that encode agreed decisions."""

    @classmethod
    def setUpClass(cls):
        cls.suite = load_suite(SUITE_PATH)

    def test_server_capacity_is_sized_for_the_longest_tier_workload(self):
        server_len, cap = server_capacity(self.suite, "m5max-64gb", "qwen4-35b-a3b-nvfp4")
        self.assertEqual(server_len, 4096)
        self.assertEqual(cap, capacity(self.suite, "m5max-64gb", "qwen4-35b-a3b-nvfp4", max_seq_len=4096))

    def test_committed_corpus_matches_manifest(self):
        self.assertEqual(verify_corpus(self.suite), [])

    def test_tiers_are_hardware_classes_in_order(self):
        self.assertEqual(
            [t.id for t in self.suite.tiers],
            ["mini", "desktop", "desktop-cluster", "datacenter"],
        )

    def test_rtx_pro_6000_and_mi350x_are_datacenter(self):
        self.assertEqual(self.suite.boxes["rtx-pro-6000-96gb"].tier, "datacenter")
        self.assertEqual(self.suite.boxes["mi350x-288gb"].tier, "datacenter")

    def test_memory_configs_are_separate_desktop_boxes(self):
        for box_id in (
            "m5max-64gb",
            "m5max-128gb",
            "mac-studio-m4max-128gb",
            "mac-studio-m3ultra-512gb",
            "dgx-spark-128gb",
            "ai-max-395-128gb",
        ):
            with self.subTest(box=box_id):
                self.assertEqual(self.suite.boxes[box_id].tier, "desktop")
        self.assertEqual(self.suite.boxes["m5max-64gb"].memory_gib, 64)
        self.assertEqual(self.suite.boxes["m5max-128gb"].memory_gib, 128)

    def test_mini_boxes(self):
        self.assertEqual(self.suite.boxes["macmini-m4-16gb"].tier, "mini")
        self.assertEqual(self.suite.boxes["rtx-4050-laptop-6gb"].tier, "mini")

    def test_cluster_pairs_and_their_status(self):
        boxes = self.suite.boxes
        self.assertEqual(boxes["dgx-spark-tp2"].status, "measured")
        for box_id in ("mac-studio-tb5-pair", "ai-max-395-pair"):
            with self.subTest(box=box_id):
                self.assertEqual(boxes[box_id].tier, "desktop-cluster")
                self.assertEqual(boxes[box_id].status, "planned")
                self.assertEqual(boxes[box_id].nodes, 2)

    def test_every_tier_runs_prose_and_code(self):
        for tier in self.suite.tiers:
            kinds = {self.suite.workloads[w].kind for w in tier.workloads}
            with self.subTest(tier=tier.id):
                self.assertEqual(kinds, {"prose", "code"})

    def test_every_code_prompt_has_a_compiler(self):
        code = [c for c in self.suite.corpus.values() if c.kind == "code"]
        self.assertGreaterEqual(len(code), 4)
        for item in code:
            with self.subTest(prompt=item.id):
                self.assertIn(item.lang, self.suite.compilers)

    def test_m5max_64gb_holds_qwen4_nvfp4_at_short_context_only(self):
        short = capacity(self.suite, "m5max-64gb", "qwen4-35b-a3b-nvfp4", max_seq_len=2048)
        full = capacity(self.suite, "m5max-64gb", "qwen4-35b-a3b-nvfp4", max_seq_len=262144)
        self.assertTrue(short.fits)
        self.assertFalse(full.fits)

    def test_per_slot_state_caps_the_m5max_64gb_ladder(self):
        short = capacity(self.suite, "m5max-64gb", "qwen4-35b-a3b-nvfp4", max_seq_len=2048)
        self.assertLess(short.max_slots, 64)
        self.assertEqual(short.ladder, (1, 8, 32))

    def test_every_build_declares_per_slot_state(self):
        for build in self.suite.builds.values():
            with self.subTest(build=build.id):
                self.assertGreater(build.state_bytes_per_slot, 0)

    def test_m5max_128gb_holds_qwen4_nvfp4_at_full_context(self):
        full = capacity(self.suite, "m5max-128gb", "qwen4-35b-a3b-nvfp4", max_seq_len=262144)
        self.assertTrue(full.fits)

    def test_measured_boxes_name_existing_recipes(self):
        for box in self.suite.boxes.values():
            if box.status == "planned":
                continue
            for build_id, recipe in box.recipes.items():
                with self.subTest(box=box.id, build=build_id):
                    self.assertTrue((REPO_ROOT / recipe).is_file(), recipe)


if __name__ == "__main__":
    unittest.main()
