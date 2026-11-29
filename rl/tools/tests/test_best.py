"""best.py: rl/best.tsv rows against the result files, the generated block, and the real repository."""
import io
import os
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr

import helpers
import best

HEADER = "key\tlabel\tmodel\tfile\tselector\tbaseline\ttier\n"
SEL = "output_token_throughput_tps:concurrency=32"


def csv_text(c32, n_error=0):
    return ("concurrency,n_error,output_token_throughput_tps\n1,0,100.5\n8,0,500.25\n32,%s,%s\n" % (n_error, c32))


class BestTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="best_")
        self.data("s/a_p1.csv", csv_text(3337.261))
        self.data("s/a_p2.csv", csv_text(3326.7))
        self.data("s/b_p1.csv", csv_text(2378.2))
        self.data("s/b_p2.csv", csv_text(2376.04))
        self.data("s/c_p1.csv", csv_text(3300.0))

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def data(self, rel, text):
        p = os.path.join(self.root, "rl", "data", *rel.split("/"))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", newline="") as fh:
            fh.write(text)

    def tsv(self, *rows):
        os.makedirs(os.path.join(self.root, "rl"), exist_ok=True)
        with open(os.path.join(self.root, "rl", "best.tsv"), "w", newline="") as fh:
            fh.write(HEADER + "".join("\t".join(r) + "\n" for r in rows))

    def doc(self, rel, text):
        p = os.path.join(self.root, *rel.split("/"))
        with open(p, "wb") as fh:
            fh.write(text.encode("utf-8"))
        return rel

    def run_main(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = best.main(["--root", self.root] + list(args))
        return code, out.getvalue() + err.getvalue()

    def good(self):
        self.tsv(("k_a", "kernel on", "M", "s/a_p1.csv;s/a_p2.csv", SEL, "k_b", "screen"),
                 ("k_b", "other engine", "M", "s/b_p1.csv;s/b_p2.csv", SEL, "-", "screen"))

    def test_render_copies_the_file_values(self):
        self.good()
        code, out = self.run_main()
        self.assertEqual(code, 0, out)
        self.assertIn("3,337.3 and 3,326.7 tok/s at concurrency 32", out)
        self.assertIn("k_b: 2,378.2 and 2,376.0 tok/s", out)
        self.assertIn("| screen |", out)
        self.assertNotIn("%", out)

    def test_json_rows(self):
        self.good()
        code, out = self.run_main("--json")
        self.assertEqual(code, 0)
        self.assertIn('"tier": "screen"', out)
        self.assertIn('"files": ["rl/data/s/a_p1.csv"', out)

    def test_check_passes(self):
        self.good()
        self.assertEqual(self.run_main("--check")[0], 0)

    def test_missing_file_fails(self):
        self.tsv(("k_a", "x", "M", "s/none.csv", SEL, "-", "screen"))
        code, out = self.run_main("--check")
        self.assertEqual(code, 1)
        self.assertIn("does not exist", out)

    def test_selector_without_a_row_fails(self):
        self.tsv(("k_a", "x", "M", "s/a_p1.csv", "output_token_throughput_tps:concurrency=64", "-", "screen"))
        code, out = self.run_main("--check")
        self.assertEqual(code, 1)
        self.assertIn("0 rows", out)

    def test_cell_with_a_failed_request_fails(self):
        self.data("s/e.csv", csv_text(3000.0, n_error=2))
        self.tsv(("k_a", "x", "M", "s/e.csv", SEL, "-", "screen"))
        code, out = self.run_main("--check")
        self.assertEqual(code, 1)
        self.assertIn("failed request", out)

    def test_bad_tier_unknown_baseline_duplicate_and_hub_id(self):
        self.tsv(("k_a", "x", "M", "s/a_p1.csv", SEL, "nope", "fast"),
                 ("k_a", "see L-I2-59", "M", "s/a_p1.csv", SEL, "-", "paired(0)"))
        code, out = self.run_main("--check")
        self.assertEqual(code, 1)
        for want in ("tier 'fast'", "baseline 'nope'", "duplicate key", "hub row id", "paired(0)"):
            self.assertIn(want, out)

    def test_file_outside_data_fails(self):
        self.tsv(("k_a", "x", "M", "../best.tsv", SEL, "-", "screen"))
        code, out = self.run_main("--check")
        self.assertEqual(code, 1)
        self.assertIn("path under rl/data", out)

    def test_bad_header_is_bad_input(self):
        os.makedirs(os.path.join(self.root, "rl"), exist_ok=True)
        with open(os.path.join(self.root, "rl", "best.tsv"), "w") as fh:
            fh.write("key\tlabel\n")
        self.assertEqual(self.run_main("--check")[0], 2)

    def test_not_distinguished_within_ten_percent(self):
        self.tsv(("k_a", "x", "M", "s/a_p1.csv;s/a_p2.csv", SEL, "k_c", "screen"),
                 ("k_c", "y", "M", "s/c_p1.csv", SEL, "-", "screen"))
        self.assertIn("not distinguished at screen tier", self.run_main()[1])
        self.good()
        self.assertNotIn("not distinguished", self.run_main()[1])

    def test_paired_tier_is_not_marked(self):
        self.tsv(("k_a", "x", "M", "s/a_p1.csv;s/a_p2.csv", SEL, "k_c", "paired(7)"),
                 ("k_c", "y", "M", "s/c_p1.csv", SEL, "-", "paired(7)"))
        out = self.run_main()[1]
        self.assertNotIn("not distinguished", out)
        self.assertIn("paired(7)", out)

    def test_block_check_write_and_stale(self):
        self.good()
        text = "intro\n" + best.BEGIN + "\nold\n" + best.END + "\noutro\n"
        self.doc("README.md", text)
        code, out = self.run_main("--check", "README.md")
        self.assertEqual(code, 1)
        self.assertIn("stale", out)
        self.assertEqual(self.run_main("--write", "README.md")[0], 0)
        self.assertEqual(self.run_main("--check", "README.md")[0], 0)
        with open(os.path.join(self.root, "README.md"), "rb") as fh:
            got = fh.read().decode()
        self.assertTrue(got.startswith("intro\n") and got.endswith("\noutro\n"))
        self.assertIn("3,337.3", got)

    def test_write_keeps_crlf(self):
        self.good()
        self.doc("README.md", "a\r\n" + best.BEGIN + "\r\nold\r\n" + best.END + "\r\nz\r\n")
        self.assertEqual(self.run_main("--write", "README.md")[0], 0)
        with open(os.path.join(self.root, "README.md"), "rb") as fh:
            raw = fh.read()
        self.assertNotIn(b"\n", raw.replace(b"\r\n", b""))
        self.assertEqual(self.run_main("--check", "README.md")[0], 0)

    def test_no_block_passes_unless_required(self):
        self.good()
        self.doc("README.md", "no block\n")
        code, out = self.run_main("--check", "README.md")
        self.assertEqual(code, 0)
        self.assertIn("not checked", out)
        self.assertEqual(self.run_main("--check", "README.md", "--require-block")[0], 1)

    def test_broken_marker_pair_fails(self):
        self.good()
        self.doc("README.md", best.BEGIN + "\ntext\n")
        self.assertEqual(self.run_main("--check", "README.md")[0], 1)

    def test_lf_block_in_a_crlf_file_is_found_and_checked(self):
        self.good()
        self.doc("README.md", "a\r\n" + best.BEGIN + "\r\nold\r\n" + best.END + "\r\nz\r\n")
        self.assertEqual(self.run_main("--write", "README.md")[0], 0)
        code, out = self.run_main("--check", "README.md", "--require-block")
        self.assertEqual(code, 0, out)

    def test_mixed_line_endings_are_refused(self):
        self.good()
        wrong = best.BEGIN + "\n| k_a | M | x | 9,999.9 tok/s | - | screen | f |\n" + best.END
        self.doc("README.md", "a\r\n" + wrong + "\r\nz\r\n")
        code, out = self.run_main("--check", "README.md")
        self.assertEqual(code, 1, out)
        self.assertIn("mixed line endings", out)
        self.assertEqual(self.run_main("--write", "README.md")[0], 2)

    def test_selector_metric_must_be_a_known_one(self):
        self.data("s/e_p1.csv", csv_text(100.0, n_error=5))
        self.tsv(("k_a", "x", "M", "s/e_p1.csv", "n_error:concurrency=32", "-", "screen"))
        code, out = self.run_main("--check")
        self.assertEqual(code, 1, out)
        self.assertIn("metric", out)

    # ---- the summary (rl/best_summary.tsv) ----
    def summary_rows(self):
        # k_a 3,337.3 / 3,326.7; k_b 2,378.2 / 2,376.0 (ratio 1.40); k_c 3,300.0 (within 10 percent of k_a)
        self.tsv(("k_a", "kernel on", "M", "s/a_p1.csv;s/a_p2.csv", SEL, "-", "screen"),
                 ("k_b", "other engine", "M", "s/b_p1.csv;s/b_p2.csv", SEL, "-", "screen"),
                 ("k_c", "off", "M", "s/c_p1.csv", SEL, "-", "screen"))

    def summary(self, *rows):
        with open(os.path.join(self.root, "rl", "best_summary.tsv"), "w", newline="") as fh:
            fh.write("model\tfork\twithout\twithout_label\tvllm\n" + "".join("\t".join(r) + "\n" for r in rows))

    def test_summary_ratio_only_outside_the_screen_band(self):
        self.summary_rows()
        self.summary(("M", "k_a", "k_c", "switches off", "k_b"))
        code, out = self.run_main("--summary")
        self.assertEqual(code, 0, out)
        self.assertNotIn("| M |", out)   # the pass values are not repeated in the summary
        # one line per model: the means, then fork/without (inside the band), fork/vllm, without/vllm, and the tier
        self.assertIn("- **M**: 3,300.0 tok/s (switches off) -> 3,332.0 tok/s (this fork, switches on): within 10 "
                      "percent, not distinguished at screen tier. vllm-neuron: 2,377.1 tok/s; switches on against it: "
                      "1.40x; switches off against it: 1.39x. Tier screen.", out)
        self.assertIn("Each figure: tok/s at concurrency 32, the mean of the passes", out)
        self.assertNotIn("1.01", out)
        self.assertNotIn("%", out)

    def test_summary_tier_is_printed_for_each_model(self):
        self.tsv(("k_a", "kernel on", "M", "s/a_p1.csv;s/a_p2.csv", SEL, "-", "paired(7)"),
                 ("k_b", "other engine", "M", "s/b_p1.csv;s/b_p2.csv", SEL, "-", "screen"),
                 ("k_c", "off", "M", "s/c_p1.csv", SEL, "-", "screen"))
        self.summary(("M", "k_a", "k_c", "off", "k_b"))
        out = self.run_main("--summary")[1]
        self.assertIn("Tier paired(7) / screen.", out)
        self.assertIn("| paired(7) / screen |", out)

    def test_summary_gives_no_ratio_at_paired_tier(self):
        self.tsv(("k_a", "kernel on", "M", "s/a_p1.csv;s/a_p2.csv", SEL, "-", "paired(7)"),
                 ("k_b", "other engine", "M", "s/b_p1.csv;s/b_p2.csv", SEL, "-", "screen"),
                 ("k_c", "off", "M", "s/c_p1.csv", SEL, "-", "screen"))
        self.summary(("M", "k_a", "k_c", "off", "k_b"))
        out = self.run_main("--summary")[1]
        self.assertNotIn("1.40x", out)
        self.assertIn("paired tier: see the full table", out)

    def test_summary_unknown_key_other_model_and_empty_label_fail(self):
        self.summary_rows()
        self.tsv(("k_a", "kernel on", "M", "s/a_p1.csv;s/a_p2.csv", SEL, "-", "screen"),
                 ("k_b", "other engine", "N", "s/b_p1.csv;s/b_p2.csv", SEL, "-", "screen"))
        self.summary(("M", "k_a", "nope", " ", "k_b"))
        code, out = self.run_main("--check")
        self.assertEqual(code, 1, out)
        for want in ("without 'nope' is not a key", "is model N, not M", "without_label is empty"):
            self.assertIn(want, out)

    def test_summary_selector_must_match_the_fork_row(self):
        self.tsv(("k_a", "kernel on", "M", "s/a_p1.csv;s/a_p2.csv", SEL, "-", "screen"),
                 ("k_b", "other", "M", "s/b_p1.csv", "output_token_throughput_tps:concurrency=8", "-", "screen"))
        self.summary(("M", "k_a", "k_b", "off", "k_b"))
        code, out = self.run_main("--check")
        self.assertEqual(code, 1, out)
        self.assertIn("has selector", out)

    def test_summary_block_check_write_and_stale_beside_the_full_block(self):
        self.summary_rows()
        self.summary(("M", "k_a", "k_c", "off", "k_b"))
        self.doc("README.md", "a\n" + best.S_BEGIN + "\nold\n" + best.S_END + "\nb\n" + best.BEGIN + "\nold\n" + best.END + "\n")
        code, out = self.run_main("--check", "README.md")
        self.assertEqual(code, 1)
        self.assertIn("best-summary block is stale", out)
        self.assertIn("the best block is stale", out)
        self.assertEqual(self.run_main("--write", "README.md")[0], 0)
        self.assertEqual(self.run_main("--check", "README.md", "--require-block")[0], 0)
        with open(os.path.join(self.root, "README.md"), "rb") as fh:
            got = fh.read().decode()
        self.assertIn("1.40x", got)
        self.assertIn("| k_a | M |", got)

    def test_summary_block_alone_satisfies_require_block(self):
        self.summary_rows()
        self.summary(("M", "k_a", "k_c", "off", "k_b"))
        self.doc("README.md", best.S_BEGIN + "\nold\n" + best.S_END + "\n")
        self.assertEqual(self.run_main("--write", "README.md")[0], 0)
        self.assertEqual(self.run_main("--check", "README.md", "--require-block")[0], 0)

    def test_summary_block_without_a_summary_file_fails(self):
        self.good()
        self.doc("README.md", best.S_BEGIN + "\n" + best.S_END + "\n")
        code, out = self.run_main("--check", "README.md")
        self.assertEqual(code, 1, out)
        self.assertIn("has no rows", out)

    # ---- the steps (rl/best_steps.tsv) ----
    def steps(self, *rows):
        with open(os.path.join(self.root, "rl", "best_steps.tsv"), "w", newline="") as fh:
            fh.write("model\tkey\tlabel\n" + "".join("\t".join(r) + "\n" for r in rows))

    def test_steps_ratio_to_the_row_above_only_outside_the_band(self):
        self.summary_rows()
        self.steps(("M", "k_b", "off"), ("M", "k_c", "one switch"), ("M", "k_a", "both switches"))
        code, out = self.run_main("--steps")
        self.assertEqual(code, 0, out)
        self.assertIn("| M | off | 2,378.2 / 2,376.0 | - | screen |", out)
        self.assertIn("| M | one switch | 3,300.0 | 1.39x | screen |", out)
        self.assertIn("| M | both switches | 3,337.3 / 3,326.7 | within 10 percent, not distinguished at screen tier |", out)
        self.assertIn("tok/s at concurrency 32, pass 1 / pass 2", out)

    def test_steps_start_again_for_each_model(self):
        self.tsv(("k_a", "x", "M", "s/a_p1.csv", SEL, "-", "screen"),
                 ("k_b", "y", "N", "s/b_p1.csv", SEL, "-", "screen"))
        self.steps(("M", "k_a", "a"), ("N", "k_b", "b"))
        out = self.run_main("--steps")[1]
        self.assertIn("| N | b | 2,378.2 | - | screen |", out)

    def test_steps_bad_rows_fail(self):
        self.tsv(("k_a", "x", "M", "s/a_p1.csv", SEL, "-", "screen"),
                 ("k_b", "y", "M", "s/b_p1.csv", "output_token_throughput_tps:concurrency=8", "-", "screen"))
        self.steps(("M", "k_a", " "), ("N", "k_a", "x"), ("M", "nope", "x"), ("M", "k_b", "see trainium-rl-hub"))
        code, out = self.run_main("--check")
        self.assertEqual(code, 1, out)
        for want in ("label is empty", "is model M, not N", "'nope' is not a key", "has selector", "cites a hub"):
            self.assertIn(want, out)

    def test_steps_block_check_and_write(self):
        self.summary_rows()
        self.steps(("M", "k_b", "off"), ("M", "k_a", "on"))
        self.doc("README.md", "a\n" + best.T_BEGIN + "\nold\n" + best.T_END + "\n")
        code, out = self.run_main("--check", "README.md")
        self.assertEqual(code, 1)
        self.assertIn("best-steps block is stale", out)
        self.assertEqual(self.run_main("--write", "README.md")[0], 0)
        self.assertEqual(self.run_main("--check", "README.md", "--require-block")[0], 0)

    def test_steps_block_without_a_steps_file_fails(self):
        self.good()
        self.doc("README.md", best.T_BEGIN + "\n" + best.T_END + "\n")
        code, out = self.run_main("--check", "README.md")
        self.assertEqual(code, 1, out)
        self.assertIn("rl/best_steps.tsv has no rows", out)

    def test_real_repository_rows_are_sound(self):
        root = os.path.dirname(os.path.dirname(helpers.TOOLS))
        code, out = self.run_real(root)
        self.assertEqual(code, 0, out)
        self.assertIn("3,337.3 and 3,326.7", self.render_real(root))

    def run_real(self, root):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = best.main(["--root", root, "--check"])
        return code, buf.getvalue()

    def render_real(self, root):
        buf = io.StringIO()
        with redirect_stdout(buf):
            best.main(["--root", root])
        return buf.getvalue()


if __name__ == "__main__":
    unittest.main()
