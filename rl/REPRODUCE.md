# Reproduce the Qwen3-0.6B number of the trn2 session of 2026-11-26

Target: the pre-transposed LM head plus the temperature sampler kernel, Qwen3-0.6B, TP4 on one chip, prompt 1,024,
256 output tokens, concurrency 32, tier `screen` (two passes on one server start): the `q06_lmh_on` row of
[`best.tsv`](best.tsv), from `data/2026-11-26_trn2/lm_head/results/llmbench_b_lmh_q06_s1k_t0_p1.csv` and `_p2.csv`
(`python rl/tools/best.py` prints both values).

## What was run, and what was not

- The session ran on a trn2.48xlarge with the Neuron DLAMI and Docker. Nothing below was rerun after the session; each
  step that needs the machine is marked "not rerun".
- The patch folder of that run was copied by hand from a fork commit. `make_patch_dir.py` is the scripted form. Built from
  fork commit `9857f66`, it gives the files listed in `data/2026-11-26_trn2/lm_head/patch_sha256.txt`, and
  `sha256sum -c` on that list passes (step 1). A folder built by the script has not itself been started on a machine.
- The as-run line used a copy of `s4_x.sh` with three `sed` edits (results folder, cache folder name, container name), see
  `data/2026-11-26_trn2/lm_head/scripts/setup.sh`. The commands below use `s4_x.sh` unchanged, so results go to
  `$DATA_ROOT/results_s4`. Cores 48-51 and port 30550 are the as-run values; any four free cores of one chip work.
- As run, the `bench` was a warm start: `phaseA.sh` first ran `prof lmh_q06_s1k` (the cold compile), then `phaseB.sh` ran
  `bench lmh_q06_s1k` on that cache. Step 3 below does the cold compile inside the `bench`.

## Steps

One checkout holds the scripts, the data and the engine commits. Run from its root.

```bash
git clone https://github.com/pengchenglu1997/sglang-neuron.git && cd sglang-neuron
git rev-parse origin/upstream-main                # make_patch_dir.py takes its base from this branch of the clone
REPO=$PWD
export DATA_ROOT=$HOME/w                       # models, caches, results and llmbench live under it
export LLMBENCH_DIR=$DATA_ROOT/llmbench        # 22b_llmbench_grid.sh looks here, s4_prep.sh clones to here
# VENV overrides the venv path of s4_x.sh, s4_run.sh and s4_8b.sh (default /opt/aws_neuronx_venv_torch_neuronx_2_14_0);
# s4_prep.sh (step 2) has that path fixed
cd rl

# 1. patch folder from a commit of this checkout (no machine needed)
python make_patch_dir.py --ref 9857f66 --out $DATA_ROOT/patch_9857f66
(cd $DATA_ROOT/patch_9857f66 && sha256sum -c $REPO/rl/data/2026-11-26_trn2/lm_head/patch_sha256.txt)   # an OK line per file

# 2. image, models, GSM8K, llmbench at its pinned commit (not rerun)
bash s4_prep.sh   # clones LLMBENCH_URL (default https://github.com/HolboxAI/llmbench) and checks out the pinned commit

# 3. cold compile of Qwen3-0.6B, then two temperature-0 passes and one temperature-0.8 pass (not rerun)
bash s4_x.sh bench lmh_q06_s1k 06 temperature 48-51 30550 $DATA_ROOT/patch_9857f66 \
  "RLKIT_SAMPLER_KERNEL=1 SGLANG_NEURON_LM_HEAD_PRETRANSPOSED=1" t

# 4. the table (not rerun)
python s4_table.py $DATA_ROOT/results_s4
```

Step 3 ends with `S_DONE bench lmh_q06_s1k`. Server flags and concurrency (1, 8, 32) are set inside `s4_x.sh`; the defaults of
`22b_llmbench_grid.sh` give 64 requests per cell (`LB_REQ`) after 4 warm-up requests (`LB_WARM`).

## Where the output lands and what to compare with

- Benchmark files: `$DATA_ROOT/results_s4/llmbench_b_lmh_q06_s1k_t0_p1.csv`, `_p2.csv` and `_t08.csv` (with `.yaml`).
  The server record is `76_serve_b_lmh_q06_s1k.jsonl` in the same folder.
- Compare the `c32` column of `s4_table.py` with the published files:
  `python s4_table.py data/2026-11-26_trn2/lm_head/results | grep lmh_q06_s1k_t0`.
  Published c32: 3,337.3 and 3,326.7 tok/s; c1 325.8 and 326.3; c8 1,639.9 and 1,654.6.
- Spread: the three control starts with both switches on, in `data/2026-11-26_trn2/kv_decode/` (tags `ctl`, `ctl2`,
  `ctl3`; patch folder `sglang_neuron_int_topk`, not published, same two switches), gave 3,341.1 to 3,357.5 at c32. The
  machine was shared.
- Both switches off gives 2,452.9 and 2,446.6 at c32 (`lm_head/results/llmbench_b_lmh_q06_s0n_t0_p1.csv` and `_p2.csv`);
  a run that lands there did not get the switches.

## Notes on the quick start

These notes belong to the five-step quick start in the [top-level README](../README.md); "step N" below is its step N.

- Disk: Qwen3-0.6B is 1.5 GB and Qwen3-8B 16 GB on disk. Preparing the session (the image, both models and the benchmark
  client) took the used disk from 33 GB to 88 GB (33 GB in `rl/data/2026-11-26_trn2/serving/driver_logs/s4_prep.log`, 88 GB at the start of
  the next phase in `s4_phaseA.log` beside it). Compile caches come on top.
- Image: the Neuron SDK in it is 2.33.0. The full driver version is in upstream's requirements list.
- First start: it compiles. The session's harness waited up to 2,400 s for a start; the measured cold starts are in
  [docs/rl/RESULTS.md](../docs/rl/RESULTS.md) section 9. With a filled cache the measured starts were ready in 159 to 355 s
  (`ready_s` in the session's `76_serve_*.jsonl` files). Later starts on the same `SGL_CACHE` reuse it.
- Trn3: upstream validates its LLMs on Trn3 only, so a start on trn2 may be refused by the plugin. In the measured session the
  Qwen3-0.6B and Qwen3-8B starts were not refused. If yours is, retry with the released image (recipe below): a refusal there
  too comes from the plugin, not from this fork's files.
- Newer code: `--ref origin/main` in step 1 gives the current files, which may not be the measured ones; `sha256sum -c`
  checks only the 7 listed files, so compare the file count that `make_patch_dir.py` prints with 7.
- What ran: the session of 2026-11-26 started every server through `rl/srv_sglang_neuron.sh` with these image, variables and
  flags (as recorded in its `76_serve_*.jsonl` files). Not run as typed here: its patch folder was copied by hand (a folder
  from step 1 holds the same files by `sha256sum`, but was never started), and step 5's commands were not run. Nothing was
  rerun since. Building the plugin from this fork's source, as upstream's README describes, was not tried on hardware.
- Measure the table yourself: this file's own steps 2 and 3 (not the README's) prepare the benchmark client (llmbench at the commit pinned in
  `rl/s4_prep.sh`) and run it. Once the server was ready, each pass took about 75 s on Qwen3-0.6B and 198 s on Qwen3-8B;
  preparing took 8 minutes (`s4_prep.log`). Latency and time to first token: every cell is in `rl/data/2026-11-26_trn2/tables.txt`.
- A start whose benchmark lands on the "switches off" row of the table did not get the switches (see "Where the output lands" above).

## Other server recipes

All of them replace step 3 of the quick start; steps 4 and 5 stay the same except for the names noted.

- Fork, switches off: step 3 with `SGL_ENV=""` (the session passed `SGLANG_NEURON_LM_HEAD_PRETRANSPOSED=0`, the default).
- Released image: step 3 with no `SGL_PATCH_DIR` and no `SGL_ENV`, and `SGL_CACHE=$W/cache_rel_q06`. Keep one cache for the
  fork's files and another for the released image: a cache records the digest of the kernel sources that built it and
  refuses other sources. The measured runs used one cache per server.
- Qwen3-8B: repeat the README step 2 `hf download` with `Qwen/Qwen3-8B` (and `/models/Qwen3-8B`), then start with its own script, folder, cache and name
  (the `W`, `SGL_CORES` and other variables of README step 3 as there):
  ```bash
  SGL_SCRIPT=/opt/sglang-neuron/examples/qwen3_8b/run_server.sh SGL_PATCH_DIR=$W/patch_9857f66 SGL_CACHE=$W/cache_fork_q8 \
    SGL_ENV="RLKIT_SAMPLER_KERNEL=1 SGLANG_NEURON_LM_HEAD_PRETRANSPOSED=1" \
    bash rl/srv_sglang_neuron.sh start $W/models/Qwen3-8B 30000 sgn_q8
  ```
  Use `sgn_q8` and `/models/Qwen3-8B` in steps 4 and 5.

## Switch details

- On Qwen3-8B the switches add nothing distinguished; the gap to vllm-neuron there is the released SGLang-Neuron's own.
- Sampler kernel: only the value 1 turns it on; any other value leaves it off without an error. The Qwen3-8B rows of the README
  table start from the released image, not from the fork with switches off ([docs/rl/RESULTS.md](../docs/rl/RESULTS.md)
  section 8.5, 2026-11-24). Sampled outputs are not seed-for-seed equal to the released sampler.
- Pre-transposed LM head: values other than 0 and 1 are refused. Qwen3-8B does not tie its embeddings, so only the layout
  changes there; the extra vocabulary shard of a tied model (Qwen3-0.6B) is not measured.
- Correctness, full wording: [docs/rl/RESULTS.md](../docs/rl/RESULTS.md) sections 8.5 and 9 (LM head off against on, both with the
  kernel: the same tokens on 20 of 20 prompts on both models; the 44 of 60 sequences at temperature 0.8 with fixed request seeds,
  cause of the other 16 not examined).
- Kernel against the released samplers, temperature 0, 20 prompts: the kernel equals the released greedy sampler on 20 of 20
  (Qwen3-0.6B) and the released temperature sampler on 20 of 20 (Qwen3-8B). On Qwen3-0.6B the released temperature and greedy
  samplers differ from each other on 3 of 20 prompts, so the kernel matches the released temperature sampler on 17 of 20 there;
  that is not a kernel defect.
- LM head: "helped on Qwen3-0.6B" is the concurrency-32 result, with the kernel on.
- Start-up: with an empty compile cache the Qwen3-0.6B servers were ready in 556.6 to 606.4 s and the Qwen3-8B servers in
  828.1 to 833.1 s, several servers compiling at once ([docs/rl/RESULTS.md](../docs/rl/RESULTS.md) section 9, tier once); a warm start took 159 to 355 s.
- Sampler: every SGLang-Neuron server, the baselines included, ran the `temperature` sampler (`SGLANG_NEURON_SAMPLER=temperature`).
  On 2026-11-24 the released `greedy` sampler and the sampler kernel were not distinguished at concurrency 32
  ([docs/rl/RESULTS.md](../docs/rl/RESULTS.md) section 8.5), so with `greedy` expect a smaller gain. The correctness results of the
  sampler kernel are those of its 2026-11-24 build, branch `feat/sampler-kernel`.
- Confidence: tier `screen` is one session, two passes on one server start per row, other jobs running on other chips of the
  same machine. The 10 percent band is a provisional threshold ([METHOD.md](METHOD.md) section 1).
- One more check for step 5, that the 7 patch files are mounted (not run as typed, like the rest of step 5):
  `docker inspect -f '{{range .Mounts}}{{println .Destination}}{{end}}' sgn_q06 | grep -c sglang_neuron/`
- [vllm-neuron](https://github.com/vllm-project/vllm-neuron) is the vLLM plugin for Trainium.
- `main` also carries a compile-cache stamp fix with no switch ([docs/rl/RESULTS.md](../docs/rl/RESULTS.md) section 8.2).
