# rl/: team tooling for RL post-training on Trainium2

New here to check a number: start at [`REPRODUCE.md`](REPRODUCE.md) (one number, step by step) and the README of a
session folder under [`data/`](data/) (what ran, which files hold what).

This folder is team tooling. It is not part of sglang-neuron and never travels upstream (`rl/tools/upstream_ready.sh`
fails a branch that carries it). It holds the scripts that measure the engine changes of this fork, the raw files they
wrote, and the checks that keep the public text honest. Paths below are relative to this folder; scripts sit at the top
level because the records, `backends.json` and every script's `sys.path` name them.

- Raw result files: [`data/`](data/). Kernel notes: [`docs/rl/KERNELS.md`](../docs/rl/KERNELS.md). Upstream status:
  [our pull requests](https://github.com/sgl-project/sglang-neuron/pulls?q=is%3Apr+author%3Apengchenglu1997), or `bash rl/tools/fork_state.sh`.
- Rules for a measurement and what a public number may claim: [`METHOD.md`](METHOD.md). Headline numbers and their tier:
  [`best.tsv`](best.tsv), printed by `python rl/tools/best.py`.
- Rebuild one number from a single checkout: [`REPRODUCE.md`](REPRODUCE.md).
- Per-probe index (question, hardware, result files): [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).
- Recipe for a Miles trainer driving trn2 rollout engines (up to the first launch; not run end to end): [`docs/rl/recipes/rl-loop-trn2.md`](../docs/rl/recipes/rl-loop-trn2.md).

## Script groups

| Group | Files | Role |
|---|---|---|
| Core library | `rl_common.py`, `rollout_client.py`, `server_ctl.py`, `backends.json`, `mk_alt.py` | result format, HTTP client, server start and stop from `backends.json` |
| Trainers and loop | `trainer.py`, `ptrainer.py`, `trainer8b.py`, `30_rl_loop.py` | LoRA policy-gradient trainers and the GRPO-style loop (`--backend`, `--sync-payload`, `--overlap`, `--seed`) |
| Server launchers | `srv_sglang_neuron.sh`, `srv_vllm_neuron_docker.sh`, `srv_sglang_cuda_docker.sh`, `srv_other.sh`, `nki_index_check.py` | one script per engine |
| Probes | `20_` to `82_*.py` and `*.sh` | one script per timing or correctness question; see `docs/EXPERIMENTS.md` |
| Session scripts | `50_run_trn2_session.sh`, `run_night_1121.sh`, `run_shape_1122.sh`, `run_w1w2.sh`, `r9_run.sh`, `s4_*.sh`, `s4_*.py`, `scripts/` | the order in which probes ran on one machine, as run |
| Benchmark client | `22_llmbench.sh`, `22b_llmbench_grid.sh` | llmbench grid (the setting is in `METHOD.md` section 7) |
| Patch folders | `make_patch_dir.py`, `patch_manifest.py`, `patches/` | build the folder a server mounts from a fork commit; `patches/` is the frozen as-run in-place patch |
| Weight and checkpoint tools | `lora_merge.py`, `mk_ulp.py`, `untie_ckpt.py` | merge an adapter, perturb or untie a checkpoint |
| Report helpers | `60_report_figures.py`, `59b_` to `59d_`, `63_padding_share.py`, `77_pair_table.py`, `81_opt_table.py` | tables and figures read from result files |
| Selftests | `selftest_*.py` | no device, no server; see below |
| Data | `data/<date>_<tag>/` | raw result files of each session, with its README and sha256 list; frozen once merged |
| Records | `docs/` | session records and plans, frozen |
| Checks | `tools/` | the team checks and the generators below |

Corrections to frozen session READMEs (the file stays byte-identical; the correction is written here):
- `data/2026-11-26_trn2/README.md` says the scripts that wrote its files are "at the top level of this repository". Since the
  import they are at the top level of `rl/` (this folder), and its `docs/EXPERIMENTS.md` link is this folder's `docs/EXPERIMENTS.md`.
- `data/2026-11-26_trn2/lm_head/PATCH_MANIFEST.txt` was added after the session: the output of
  `python rl/make_patch_dir.py --ref 9857f66` (`REPRODUCE.md`). The served folder was copied by hand; its 7 lines equal the
  as-run record `lm_head/patch_sha256.txt` line for line; `data/2026-11-26_trn2/SHA256SUMS.patch_manifest` lists its sha256. A
  `hardware-verified` pull request can cite `rl/data/2026-11-26_trn2` for those 7 files (check F2).

## Tools (`rl/tools/`)

| Command | What it answers |
|---|---|
| `python rl/tools/best.py` | the headline numbers with tier and baseline; `--check` reads every file |
| `python rl/tools/switches.py` | the environment variables this fork's engine changes add, read from the code |
| `bash rl/tools/fork_state.sh` | branches, open pull requests, our upstream pull requests and issues, what main has that integration lacks |
| `python rl/tools/upstream_watch.py --print` | the open upstream pull requests and which of them touch paths our engine work changes; how far `upstream-main` is behind (see Upstream watch below) |
| `bash rl/tools/upstream_ready.sh <branch>` | whether a branch carries only engine paths and its CPU tests pass; "no test found" and "cannot run tests" (a missing module) have exit statuses of their own (its header) |
| `rl/tools/selftest_template.py` | the CPU selftest a change for upstream copies to `tests/<area>/selftest_<topic>.py` |
| `python rl/tools/rewrite_links.py` | the links that still point into the former run repository (dry run) |
| `python rl/tools/migration/numbers_moved.py --base origin/main` | every numeral a documentation change removed from `README.md` and `docs/rl/`, and the line of `rl/` that holds it now |
| `python rl/tools/migration/integration_lines.py` | the lines `docs/rl/` has only on `integration`, and whether each is on `main` now |
| `python rl/tools/scrub_check.py <paths>` | machine, account and name leaks, before every push |

### Upstream watch

The workflow `upstream-watch.yml` runs `rl/tools/upstream_watch.py --update` once a day. It only reads the upstream repository and
keeps the issue "Upstream watch" of this fork current. The body lists the open upstream pull requests in three groups: those that
touch our files (not ours), ours, and the others, and shows how far `upstream-main` is behind. Our files are the engine paths that
`main` changes against `upstream-main` (team paths and documents, `docs/` and `*.md`, excluded; `integration` is not counted, it also carries other authors' upstream pull requests). A run that finds a change (new, merged, closed,
reopened, ready or draft pull request, new commits on one that touches our files, upstream moved) adds one comment that says so;
any other difference in the generated text rewrites the body without a comment. A closed issue is reopened by the next write.
What to do when a pull request touches our files: AGENTS.md section 4.

By hand, for everyone: `git fetch` the fork remote, then `GITHUB_TOKEN=$(gh auth token) python rl/tools/upstream_watch.py --print`.
It writes nothing; "our files" and the mirror come from the local copies of `upstream-main`, `main` and `integration`, whose
shas the report prints. Running the workflow (`gh workflow run upstream-watch.yml -R pengchenglu1997/sglang-neuron`) is the lead's
step and writes the issue and a comment. Two conditions outside the code: GitHub stops scheduled workflows of a repository with no
activity for 60 days (a run by hand starts them again), and the first run creates the issue, so issues must be enabled on the fork
(a repository setting the lead turns on); until then the run fails with an error.

## Selftests

From the repository root:

```bash
for f in rl/selftest_*.py; do python "$f"; done       # needs git and bash; each prints its own pass line
python -m unittest discover -s rl/tools/tests -p 'test_*.py'
python rl/tools/best.py --check
python rl/tools/switches.py --check
python rl/tools/check_tables.py
```

`rl/selftest_*.py` and the unittest run are what the required CI check F9 runs. The tests that need a checkout of
another project (`62_lazy_delta_test.py`, `66_pull_weights_shim_test.py`) are not in that loop; their headers say how
to point them at it.

## Branches, and the tables of the top-level README

The rules are in [`AGENTS.md`](../AGENTS.md) section 3; in short:

| Branch | What it holds | Who writes to it |
|---|---|---|
| `main` | Upstream, our changes that ran on Trainium2, and the team paths. Engine work that did not run on a device starts on `integration`. | Pull request: no label for team paths only, `hardware-verified` for an engine change |
| `integration` | `main`, plus changes that did not run on hardware, plus upstream pull requests we carry | Pull request labelled `cpu-only` (did not run on a device) or `hardware-verified`; team paths change only as a sync from `main` |
| `upstream-main` | Upstream `main`, unchanged; moved by hand | Nobody; it is a copy |
| `feat/*`, `fix/*` | One piece of work each; a branch for upstream starts from `upstream-main` | Whoever claimed the work |

The README's summary compares the fork with switches off for Qwen3-0.6B (`q06_off`) and the released image for Qwen3-8B
(`q8_rel`); the pairs are in [`best_summary.tsv`](best_summary.tsv), the switch-by-switch rows in
[`best_steps.tsv`](best_steps.tsv), both rendered by `python rl/tools/best.py --write README.md`. Tasks, the results
ledger and plans are in the team hub (private, team members only), linked from `AGENTS.md`.

## License

Apache-2.0, as the repository. The files under `patches/sglang_neuron_v0.1.0_inplace/` are modified copies of
sgl-project/sglang-neuron at tag v0.1.0 (Apache-2.0); `orig/` holds the unmodified v0.1.0 files.
