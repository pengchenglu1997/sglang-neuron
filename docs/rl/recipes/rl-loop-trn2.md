# Recipe: a Miles trainer driving SGLang-Neuron rollout engines on trn2

A recipe up to the first launch command, not a result. Nothing below ran end to end; the only measured pieces are the ones
the status table points to in [RESULTS.md](../RESULTS.md). Every server start and every use of the machine needs a human yes
typed in the session ([AGENTS.md](../../../AGENTS.md) section 7). Sources read: radixark/miles `863ec92` (main, committed
2026-11-27), sgl-project/sglang-neuron pull requests 20 (head `ecee5f3`) and 21 (head `f417fa2`), both on upstream `4e24326`
(= tag v0.1.0), and SGLang `43881a7` (the one under the plugin, `docker/Dockerfile`). Miles file:line citations are at `863ec92`.

## 1. The run

- Trainer: Miles (`train_async.py`, FSDP backend, GRPO) on a CUDA GPU machine. Miles has no Neuron or host-only trainer:
  `miles/platforms/__init__.py:57-65` accepts only `cuda` or `tpu`, and the disk-delta protocol calls `torch.cuda` (`protocols/delta.py:144`, `:415-420`).
- Rollout: one SGLang-Neuron v0.1.0 engine on one trn2 chip (TP4), with the files of upstream pull requests 20 and 21 mounted over the image.
- Sync: Miles `disk-delta`, full weights. Miles writes a delta per sync to a shared folder; the engine's `/pull_weights` patches
  a local checkpoint; `/update_weights_from_disk` reloads it in place.
- Model: Qwen3-0.6B. Ours: the launcher `rl/srv_sglang_neuron.sh`, the patch-folder tool `rl/make_patch_dir.py`, the replay
  `rl/64_miles_replay.py`, the fallback proxy `rl/66_pull_weights_shim.py`. Upstream: Miles, the image, pull requests 20 and 21.

## 2. Status

| Piece | Status | Where |
|---|---|---|
| Engine with pull request 20 (in-place reload from disk) | ran on hardware: trn2, TP4, Qwen3-0.6B and Qwen3-8B, equal to a fresh start | [RESULTS.md 8.1](../RESULTS.md#81-upstream-pr-20-on-its-own-branch) |
| `/pull_weights` of pull request 21 | read only; its merge with pull request 20 builds a patch folder and byte-compiles, off the device | this page, section 4 |
| `/pull_weights` of our shim `rl/66_pull_weights_shim.py` | off-device test only, with Miles's own publisher (`rl/66_pull_weights_shim_test.py`) | [rl/docs/EXPERIMENTS.md](../../../rl/docs/EXPERIMENTS.md) section 6 |
| Replay of Miles's calls `rl/64_miles_replay.py` | off-device test only, against `rl/selftest_fake_server.py` | same |
| Miles trainer | read only; never installed or run by us | - |
| Miles to external engines (`--rollout-external-engine-addrs`) | read only; Miles's own test of it uses NCCL sync, not disk-delta | `tests/e2e/short/test_qwen2.5_0.5B_external_rollout.py` |
| Full-weight disk-delta, Miles to SGLang-Neuron | unknown; no run anywhere of ours; the trn3 report is in the pull request 21 text | - |
| LoRA through Miles | unknown; disk-delta refuses LoRA (`miles/utils/arguments.py:1657`) | section 8 |
| Our own RL loop (not Miles), in-place adapter sync | ran on hardware: trn2, 8 engines | [RESULTS.md 1](../RESULTS.md#1-rl-loop-at-qwen3-06b) |

## 3. Prerequisites and versions

| What | Value |
|---|---|
| Miles | `git clone https://github.com/radixark/miles && git -C miles checkout 863ec92c2870d1a03b859cebb7fe0dbdef6ef7a1` |
| Engine refs | upstream `4e2432622bfab2c6663d12286a6813ef1a40bfe6`, pull request 20 head `ecee5f3f4e907acab2a1dbbc1449cf721f79679a`, pull request 21 head `f417fa29d581acc974d7e622e7a745e54f731747` |
| Engine image | `public.ecr.aws/neuron/pytorch-inference-sglang-neuron:v0.1.0-neuron-py314-sdk-2.33.0-ubuntu26.04` (default of `rl/srv_sglang_neuron.sh`) |
| Trainer machine | Linux, Python 3.11 or 3.12, a GPU Miles lists (`docs/getting-started/installation.md`); Ray, sglang and sglang-router installed (Docker image `radixark/miles`, or the pip wheel for FSDP) |
| Model | the same `Qwen/Qwen3-0.6B` bytes on both machines: Miles seeds its baseline from `--hf-checkpoint` and every xor delta is checked against it (`protocols/delta.py:194-224`) |
| Shared storage | one folder (`$DELTA`) visible to the trainer and to the trn2 host at the same path (`miles/utils/arguments.py:1658-1661`), or a post-write hook that copies each version over (section 7) |
| Local checkpoint | a new, empty, writable folder (`$LOCAL`) on the trn2 host for every run |
| Ports | engine container 30000, published on the trn2 host at `127.0.0.1:30000` only (`rl/srv_sglang_neuron.sh`); the trainer reaches it through an SSH tunnel |

## 4. Engine side (trn2 host)

```bash
# 0. a full clone of this fork (AGENTS.md section 0) with the upstream remote; REPO is its root
W=$HOME/w && mkdir -p $W/models && cd $REPO
git fetch upstream pull/20/head:pr20 pull/21/head:pr21          # check: ecee5f3 and f417fa2
git worktree add -b miles-engine $W/eng pr20 && cd $W/eng
git merge --no-ff pr21    # one conflict, sglang_neuron/general_plugin.py in _register_launch_hooks: keep both registrations
git add sglang_neuron/general_plugin.py && git commit --no-edit && cd $REPO
python3 rl/make_patch_dir.py --fork $W/eng --ref miles-engine --out $W/patch_pr20_21   # "6 files": 3 of PR 20, 3 of weight_sync/
# 1. image, model, and the checksum libraries Miles may ask for (xxhash and blake3 are not in docker/requirements-lock.txt)
IMAGE=public.ecr.aws/neuron/pytorch-inference-sglang-neuron:v0.1.0-neuron-py314-sdk-2.33.0-ubuntu26.04
docker pull $IMAGE
docker run --rm -v $W/models:/models $IMAGE hf download Qwen/Qwen3-0.6B --local-dir /models/Qwen3-0.6B
docker run --rm --entrypoint python3 $IMAGE -c "import zstandard; import xxhash" || echo "no xxhash: use adler32 (section 5)"
# 2. the folders Miles names: the same two strings on the trainer, on this host and in the container; a new LOCAL per run
export DELTA=/mnt/miles/delta LOCAL=/mnt/miles/local_run1
sudo mkdir -p $DELTA $LOCAL && sudo chown $(id -u):$(id -g) $DELTA $LOCAL   # DELTA: the shared folder (section 3)
# 3. start: pull requests 20 and 21 only, fork switches unset, the launch flags of RESULTS.md 8.1
export MODELS_ROOT=$W/models SGL_CACHE=$W/cache_miles SGL_CORES=0-3 SGL_SAMPLER=temperature
export SGL_EXTRA="--context-length 1024 --chunked-prefill-size 1024 --max-running-requests 32 --max-total-tokens 32768 --cuda-graph-bs-decode 32"
SGL_PATCH_DIR=$W/patch_pr20_21 SGL_MOUNTS="$DELTA:$DELTA:ro $LOCAL:$LOCAL" \
  bash rl/srv_sglang_neuron.sh start $W/models/Qwen3-0.6B 30000 sgn_miles
until curl -sf http://127.0.0.1:30000/health >/dev/null; do
  [ "$(bash rl/srv_sglang_neuron.sh alive sgn_miles)" = true ] || { bash rl/srv_sglang_neuron.sh logs sgn_miles | tail -50; break; }
  sleep 10; done
docker exec sgn_miles python3 -c "import sglang_neuron.weight_sync.pull_weights"   # the new package files were mounted
```

The fallback for a stock v0.1.0 engine is the shim: `python3 rl/66_pull_weights_shim.py --port 30001 --upstream http://127.0.0.1:30000 --base-dir $W/models/Qwen3-0.6B --host-root $W --served-root <container path of $W>` (its header), with Miles pointed at port 30001. It needs `$W` mounted into the container and pull request 20 still mounted.

## 5. Trainer side (GPU machine)

```bash
ssh -N -L 30000:127.0.0.1:30000 <trn2-host> &            # Miles then sees the engine at 127.0.0.1:30000
cd miles                                                  # at 863ec92, inside the radixark/miles image or a venv with the wheel
export DELTA=/mnt/miles/delta LOCAL=/mnt/miles/local_run1 M=$HOME/models D=$HOME/datasets   # DELTA and LOCAL as on the trn2 host
hf download Qwen/Qwen3-0.6B --local-dir $M/Qwen3-0.6B    # compare sha256sum of *.safetensors with the trn2 copy
# GSM8K as prepare() of tests/e2e/fsdp/test_qwen3_0.6B_fsdp_disk_delta.py downloads it, so that $D/gsm8k/train.parquet exists
export MILES_ARGS="--hf-checkpoint $M/Qwen3-0.6B --prompt-data $D/gsm8k/train.parquet --input-key messages --label-key label \
 --apply-chat-template --rollout-shuffle --rm-type math --num-rollout 2 --rollout-batch-size 32 --n-samples-per-prompt 8 \
 --rollout-max-response-len 512 --rollout-temperature 1 --global-batch-size 256 \
 --advantage-estimator grpo --kl-loss-coef 0.00 --kl-loss-type low_var_kl --kl-coef 0.00 --entropy-coef 0.00 --eps-clip 0.2 --eps-clip-high 0.28 \
 --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98 \
 --train-backend fsdp --actor-num-nodes 1 --actor-num-gpus-per-node 1 \
 --rollout-external-engine-addrs 127.0.0.1:30000 --rollout-num-gpus 4 --rollout-num-gpus-per-engine 4 \
 --update-weight-transfer-mode disk-delta --update-weight-disk-dir $DELTA --update-weight-local-checkpoint-dir $LOCAL \
 --update-weight-delta-checksum adler32 --pause-generation-mode retract \
 --ci-test --ci-disable-kl-checker --no-enable-sample-ownership-checker"
python3 -I miles_trn2_launch.py      # from a folder outside the checkout; the file is below
```

`miles_trn2_launch.py` (the call of `tests/e2e/fsdp/test_qwen3_0.6B_fsdp_disk_delta.py:80-85`; it starts a local Ray cluster and submits the job):

```python
import os
import miles.utils.external_utils.command_utils.legacy as U
U.execute_train(train_args=os.environ["MILES_ARGS"], num_gpus_per_node=1, megatron_model_type=None, train_script="train_async.py")
```

Fields that matter here, and why (Miles `863ec92`):
- `--rollout-external-engine-addrs`: Miles starts no engine and reads `/server_info` of each address (`miles/utils/args/configs/rollout.py:227-239`; `external_engine_provider.py:221-252`).
- `--update-weight-disk-dir`, `--update-weight-local-checkpoint-dir`: both required for disk-delta; `--lora-rank` must stay unset (`miles/utils/arguments.py:1648-1679`). Both strings reach the engine unchanged (`protocols/delta.py:182-191`, `:378-386`), so they must be container paths too.
- `--update-weight-delta-checksum adler32` (default `xxh3-128`, `rollout.py:337-348`): adler32 needs only zlib; switch back once step 1 found xxhash.
- `--pause-generation-mode retract` (the default, `rollout.py:192-204`): with `in_place` a busy engine cannot flush its radix cache after the reload and answers 400 with the new weights already loaded (SGLang `scheduler.py`, read by code only).
- `--ci-test` adds the `/model_info` read-back of the engine's weight version after each update.
- `--rollout-max-response-len 512` keeps a GSM8K prompt and its answer inside the engine's context of 1024.

## 6. Check ladder

| Step | Command | Pass |
|---|---|---|
| a0 | on the trn2 host: `curl -s 127.0.0.1:30000/server_info`, `curl -s -o /dev/null -w '%{http_code}' 127.0.0.1:30000/health_generate`, and a `POST /generate` with `input_ids`, `return_logprob: true` | `server_info` has `disaggregation_mode`, `internal_states[0].world_size`, `pp_size`; `health_generate` is 200; `meta_info` has `output_token_logprobs` as `[logprob, token_id, ...]` and `weight_version` |
| a | `python3 rl/64_miles_replay.py --base-url http://127.0.0.1:30000 --ckpt $LOCAL --source-dir $DELTA --baseline --target-version 0 --weight-version 1 --tag n6a` | summary row `miles_would_succeed: true`; `model_info` answers version 1; then stop the engine and start it again with a new `$LOCAL` |
| b | `MILES_ARGS` with `--num-rollout 0`: only the first update runs (`train_async.py:50-51`), no training | the job exits 0; `$DELTA/weight_v000001/` exists; the engine's `/model_info` gives Miles's version; the engine answers a generate after it (not paused) |
| c | `--num-rollout 2` | two rollouts and updates without an exception; `train_rollout_logprob_abs_diff` logged each step |
| d | `--num-rollout 20` | 20 updates succeed; the logprob difference stays in the range step c gave. The trn3 range in the pull request 20 text is not a pass threshold here |

Between steps, a new `$LOCAL` (section 7, stale weights). Record each step's files under `rl/data/<session>/` (AGENTS.md section 5).

## 7. Unknowns and trn3-only statements

| What | Where it is said | What to find out | How |
|---|---|---|---|
| Miles disk-delta works with SGLang-Neuron | pull requests 20 and 21 texts: Qwen3-4B TP4 and Qwen3-30B-A3B TP4/EP4 on trn3 | the same on trn2 | hardware: steps b to d |
| Qwen3-4B update time, reload equality | pull request 20 text, trn3 | trn2 has 0.6B and 8B only ([RESULTS.md 8.1](../RESULTS.md#81-upstream-pr-20-on-its-own-branch)) | hardware |
| `/server_info` shape, `/health_generate`, `/generate` fields on a Neuron engine | Miles `external_engine_provider.py:221-235`, `generate_endpoint_utils.py:214-283` | the fields of step a0 | hardware: step a0 |
| sgl-router forwards to a Neuron engine | Miles always starts its own router (`ray/rollout/router_manager.py:33-37`) | what `POST /workers` checks | read the sglang_router package, then step b |
| `--rollout-num-gpus` with external engines | Miles's external test passes it | required or ignored; checked against `world_size` or not | read `miles/utils/arguments.py` |
| `--num-rollout 0` is accepted | `train_async.py:92` loops over it | an argument check that refuses 0 | read, or step b |
| xxhash and blake3 in the image | absent from `docker/requirements-lock.txt` | import inside the image | hardware: section 4 step 1 |
| New `weight_sync/` files mount into the image | `rl/srv_sglang_neuron.sh` mounts each file of the patch folder | that the import works | hardware: last line of section 4 |
| No shared folder between the machines | Miles's post-write hook gets each version folder (`rollout.py:349-359`) | a hook that copies it to the trn2 host is enough | off the device, then step b |
| Stale weights on a reused `$LOCAL` | pull request 21 `local_checkpoint.py` keeps a marker above 0 and skips targets at or below it | traced from the code only | always a new `$LOCAL` |
| `continue_generation` calls `torch.cuda.empty_cache` | SGLang `scheduler.py` (`torch_empty_cache` defaults to true) | harmless in a Neuron process | hardware: step b |
| Pull request 20 does not drain device launches before the copy | pull request 20 `general_plugin.py` | safe under a retract pause | hardware: steps c, d |
| The trainer GPU | Miles lists NVIDIA GB, B, H, A100 and AMD MI300 | which machine; whether Miles runs on it | the team hub |
| Pull and update time under Miles on trn2 | - | measured per step | hardware: steps b to d |
| trn2 host local disk and core count for the pull (pull request 21 uses up to 32 workers) | not in our records | where `$LOCAL` lives | hardware |

## 8. Not covered

- LoRA through Miles: disk-delta refuses it (`miles/utils/arguments.py:1657`); Miles's NCCL and CUDA IPC paths need a GPU
  process. Miles's `http-lora` mode with `--http-lora-ship path` would send `POST /load_lora_adapter` with `upsert: true`
  (`protocols/http_lora.py:160-169`), a route and field not read on our engine.
- More than one engine, Miles's router policies, multi-node engines, PD disaggregation, pipeline or data parallel engines:
  pull request 20 reloads in place only with `pp_size` 1 and its text leaves data parallel out.
- Our engine switches (`RLKIT_SAMPLER_KERNEL`, `SGLANG_NEURON_LM_HEAD_PRETRANSPOSED`) and our `main` engine files: a reload with them on
  has never run ([RESULTS.md 9](../RESULTS.md#9-trn2-session-of-2026-11-26-pre-transposed-lm-head-on-main)), and the sampler
  kernel changes sampled sequences ([RESULTS.md 8.5](../RESULTS.md#85-sampler-kernel)), which would confound the first logprob
  baseline. One at a time, after step d.
- Models other than Qwen3-0.6B, the Megatron backend, async overlap tuning, checkpoint resume.
