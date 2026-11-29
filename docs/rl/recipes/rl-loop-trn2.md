# Recipe: a Miles trainer driving SGLang-Neuron rollout engines on trn2

A recipe up to the first launch command, not a result. Nothing below ran end to end; the only measured pieces are the ones
the status table points to in [RESULTS.md](../RESULTS.md). Team rule for coding agents ([AGENTS.md](../../../AGENTS.md)
section 7): an agent asks before each server start or use of the trn2 machine, and the person who runs the session types
yes; a person running these commands by hand is not asked anything. Sources read: radixark/miles `863ec92` (main, committed
2026-11-27), sgl-project/sglang-neuron pull requests 20 (head `ecee5f3`) and 21 (head `f417fa2`), both on upstream `4e24326`
(= tag v0.1.0), and SGLang `43881a7` (the one under the plugin, `docker/Dockerfile`). Miles file:line citations are at `863ec92`.

## 1. The run

- Trainer: Miles (`train_async.py`, FSDP backend, GRPO) on a CUDA GPU machine. Miles has no Neuron or host-only trainer:
  `miles/platforms/__init__.py:57-65` accepts only `cuda` or `tpu`, and the disk-delta protocol calls `torch.cuda` (`protocols/delta.py:144`, `:415-420`).
- Rollout: one SGLang-Neuron v0.1.0 engine on one trn2 chip (TP4, cores 0-3), with the files of upstream pull requests 20 and 21 mounted over the image.
- Sync: Miles `disk-delta`, full weights. Per update Miles writes a folder of changed tensors to a shared folder, calls the
  engine's `/pull_weights` (patches a local checkpoint), then `/update_weights_from_disk` (reloads it in place). Calls and
  lines: [rl/64_miles_sequence.md](../../../rl/64_miles_sequence.md); the engine never calls the trainer.
- Model: Qwen3-0.6B. Ours: the launcher `rl/srv_sglang_neuron.sh`, the patch-folder tool `rl/make_patch_dir.py`, the replay
  `rl/64_miles_replay.py`, the fallback proxy `rl/66_pull_weights_shim.py`. Upstream: Miles, the image, pull requests 20 and 21.

## 2. Status

| Piece | Status | Where |
|---|---|---|
| Engine with pull request 20 (in-place reload from disk) | ran on hardware: trn2, TP4, Qwen3-0.6B and Qwen3-8B, equal to a fresh start | [RESULTS.md 8.1](../RESULTS.md#81-upstream-pr-20-on-its-own-branch) |
| `/pull_weights` of pull request 21 | read only; built together with pull request 20 off the device: the patch folder matches `miles-engine-patch.sha256` and byte-compiles | section 4 step 0 |
| `/pull_weights` of our shim `rl/66_pull_weights_shim.py` | off-device test only, with the publisher of Miles `9011e81` (`rl/66_pull_weights_shim_test.py`); `delta.py` and `disk_delta.py` unchanged from `9011e81` to `863ec92` | [rl/docs/EXPERIMENTS.md](../../../rl/docs/EXPERIMENTS.md) section 6 |
| Replay of Miles's calls `rl/64_miles_replay.py` | off-device test only, against `rl/selftest_fake_server.py`; calls read at Miles `9011e81` | same |
| Miles trainer | read only; never installed or run by us | - |
| Miles to external engines (`--rollout-external-engine-addrs`) | read only; Miles's own test of it uses NCCL sync, not disk-delta | `tests/e2e/short/test_qwen2.5_0.5B_external_rollout.py` |
| Full-weight disk-delta, Miles to SGLang-Neuron | unknown; no run anywhere of ours; the trn3 report is in the pull request 21 text | - |
| LoRA through Miles | unknown; disk-delta refuses LoRA (`miles/utils/arguments.py:1657`) | section 8 |
| Our own RL loop (not Miles), in-place adapter sync | ran on hardware: trn2, 8 engines | [RESULTS.md 1](../RESULTS.md#1-rl-loop-at-qwen3-06b) |

## 3. Prerequisites and versions

| What | Value |
|---|---|
| Miles | `863ec92c2870d1a03b859cebb7fe0dbdef6ef7a1`, installed editable in the `radixark/miles` image (section 5 step 1) |
| Engine refs | upstream `4e2432622bfab2c6663d12286a6813ef1a40bfe6`, pull request 20 head `ecee5f3f4e907acab2a1dbbc1449cf721f79679a`, pull request 21 head `f417fa29d581acc974d7e622e7a745e54f731747` |
| Engine image | `public.ecr.aws/neuron/pytorch-inference-sglang-neuron:v0.1.0-neuron-py314-sdk-2.33.0-ubuntu26.04` (default of `rl/srv_sglang_neuron.sh`) |
| Trainer GPU | the code check is `platforms/__init__.py:57-65` (any `cuda` device); Miles's tested list is `docs/getting-started/installation.md:126-133` (NVIDIA GB300 to A100, AMD MI300X to MI355X). GPU memory and CUDA version the 0.6B FSDP run needs: unknown (not stated in what we read); Miles's own disk-delta test is registered for a 4-GPU H200 suite (`tests/e2e/fsdp/test_qwen3_0.6B_fsdp_disk_delta.py:7`) |
| Model | `Qwen/Qwen3-0.6B` revision `c1899de289a04d12100db370d81485cdf75e47ca`; `model.safetensors` sha256 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`, 1,503,300,328 bytes (Hugging Face API, read 2026-11-29). Miles seeds its baseline from `--hf-checkpoint` (`delta.py:194-224`); the engine seeds from its own model path (pull request 21 `local_checkpoint.py:86`, `pull_weights.py:28-30`) and checks each tensor's checksum on apply, so the bytes must be equal |
| Shared folder | `/mnt/miles` on the trn2 host, mounted at the same path on the trainer with sshfs (section 5 step 0). Same path because Miles sends the trainer's strings unchanged (`delta.py:186-187`, `:381-382`, `:398-400`); `arguments.py:1658-1661` only says it must be shared |
| Disk on the trn2 host | `$DELTA`: at most one `model.safetensors` (1.5 GB) per weight update, since each version holds the changed tensors only (`rollout.py:299-309`) and no line of `delta.py` or `disk_delta.py` deletes a version (`delta.py:176-178` empties `$DELTA` at start); `$LOCAL`: one full checkpoint (1.5 GB). Whether `/mnt` exists and has that space: unknown, `df -h` in section 4 step 2 |
| Ports | engine container 30000, published on the trn2 host at `127.0.0.1:30000` only (`rl/srv_sglang_neuron.sh`); the trainer reaches it through an SSH tunnel, so the GPU machine must reach the trn2 host by ssh |

## 4. Engine side (trn2 host)

Runs as written for one run number `RUN`. A line that prints `STOP` ends the session's ladder (section 6).

```bash
# 0. the engine files (CPU only; any Linux host with git and python3): pull requests 20 and 21 together
W=$HOME/w && mkdir -p $W/models
git clone https://github.com/pengchenglu1997/sglang-neuron $W/sgn && cd $W/sgn && REPO=$(pwd)   # origin = this fork
git remote add upstream https://github.com/sgl-project/sglang-neuron
git fetch upstream pull/20/head:pr20 pull/21/head:pr21
[ "$(git rev-parse pr20)" = ecee5f3f4e907acab2a1dbbc1449cf721f79679a ] && [ "$(git rev-parse pr21)" = f417fa29d581acc974d7e622e7a745e54f731747 ] || echo "STOP: a pull request head moved"
git worktree add -b miles-engine $W/eng pr20
git -C $W/eng checkout pr21 -- sglang_neuron/weight_sync
git -C $W/eng apply $REPO/docs/rl/recipes/miles-engine-general_plugin.patch    # the one merge conflict, resolved: both registrations kept
git -C $W/eng -c user.name=recipe -c user.email=none commit -qam "pull requests 20 and 21"
python3 rl/make_patch_dir.py --fork $W/eng --ref miles-engine --out $W/patch_pr20_21 || echo "STOP: patch folder"
(cd $W/patch_pr20_21 && sha256sum -c $REPO/docs/rl/recipes/miles-engine-patch.sha256) || echo "STOP: patch folder differs"
# 1. image, model, libraries
IMAGE=public.ecr.aws/neuron/pytorch-inference-sglang-neuron:v0.1.0-neuron-py314-sdk-2.33.0-ubuntu26.04
docker pull $IMAGE
python3 -m venv $W/venv && $W/venv/bin/pip install huggingface_hub numpy zstandard
$W/venv/bin/hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --local-dir $W/models/Qwen3-0.6B
sha256sum $W/models/Qwen3-0.6B/*.safetensors      # must be f47f7117... (section 3); the trainer checks the same
docker run --rm --entrypoint python3 $IMAGE -c "import zstandard" || echo "STOP: no zstandard in the image"
docker run --rm --entrypoint python3 $IMAGE -c "import xxhash" || echo "no xxhash: keep --update-weight-delta-checksum adler32"
docker run --rm --entrypoint python3 $IMAGE -c "import blake3" || echo "no blake3: not used here"
# 2. the shared folder and a new local checkpoint per run
RUN=1; export DELTA=/mnt/miles/delta LOCAL=/mnt/miles/local_run$RUN
sudo mkdir -p /mnt/miles && sudo chown $(id -u):$(id -g) /mnt/miles && mkdir -p $DELTA $LOCAL
df -h /mnt/miles        # free: 1.5 GB x (weight updates of the run + 1) at least (section 3)
# 3. start: the six files, fork switches unset, the values of the recorded run of RESULTS.md 8.1
cd $REPO
export MODELS_ROOT=$W/models SGL_CACHE=$W/cache_miles SGL_CORES=0-3 SGL_SAMPLER=temperature
export SGL_EXTRA="--context-length 1024 --chunked-prefill-size 1024 --max-running-requests 32 --max-total-tokens 32768 --cuda-graph-bs-decode 32"
SGL_PATCH_DIR=$W/patch_pr20_21 SGL_MOUNTS="/mnt/miles:/mnt/miles" bash rl/srv_sglang_neuron.sh start $W/models/Qwen3-0.6B 30000 sgn_miles
ok=no; for i in $(seq 120); do                     # 20 min cap, our choice
  curl -sf http://127.0.0.1:30000/health >/dev/null && { ok=yes; break; }
  [ "$(bash rl/srv_sglang_neuron.sh alive sgn_miles)" = true ] || break; sleep 10; done
[ $ok = yes ] || { bash rl/srv_sglang_neuron.sh logs sgn_miles | tail -50; echo "STOP: engine did not start"; }
docker exec sgn_miles python3 -c "import sglang_neuron.weight_sync.local_checkpoint" || echo "use the shim (below)"
curl -s -o /dev/null -w '%{http_code}\n' -X POST -H 'Content-Type: application/json' -d '{}' 127.0.0.1:30000/pull_weights   # 422: route there; 404: use the shim
```

What the values are:
- `make_patch_dir.py` writes every `sglang_neuron/**/*.py` that `miles-engine` changes against v0.1.0 (the fork's
  `upstream-main`), at its path in the package, plus `PATCH_MANIFEST.txt` (its header); `srv_sglang_neuron.sh` mounts each
  `.py` over the image's copy (`SGL_PATCH_DIR`, lines 39-47).
- `zstandard`: Miles compresses each changed tensor with zstd (`delta.py:255`, `:359`) and pull request 21 imports it at load
  and decompresses with it (`local_checkpoint.py:42`, `:303`, `:321`). Without it no update can be applied; this recipe has no way around that.
- `SGL_CORES`: `NEURON_RT_VISIBLE_CORES`, the four cores of TP4; `SGL_SAMPLER`: the plugin's sampler; `SGL_MOUNTS`: extra docker
  mounts (`srv_sglang_neuron.sh` lines 11-21). Cores and `SGL_EXTRA` are the ones the 8.1 run recorded in the first line of
  `rl/data/2026-11-24_trn2/75_pr20_check_pr20_q06.jsonl`; that line does not record the sampler, so it ran the launcher default `temperature`.
- `/mnt/miles` is mounted whole, not `$DELTA` and `$LOCAL` one by one: Miles deletes and recreates `$DELTA` (`delta.py:177-178`)
  and a new `$LOCAL` then needs no new mount.
- Start time in 8.1 at Qwen3-0.6B with the pull request 20 files: first start 265 s, restart 139 s (same record, lines 2 and 27;
  whether the cache was empty at the first start is not recorded). With the pull request 21 files: unknown.

Shim, only if the route check says so (the pull request 21 files do not load in the image): build a folder of pull request
20 only, `python3 rl/make_patch_dir.py --fork $W/eng --ref pr20 --out $W/patch_pr20`, start step 3 with
`SGL_PATCH_DIR=$W/patch_pr20`, then run `$W/venv/bin/python rl/66_pull_weights_shim.py --port 30001 --upstream http://127.0.0.1:30000 --base-dir $W/models/Qwen3-0.6B`
(numpy and zstandard from step 1). No `--host-root`/`--served-root`: `/mnt/miles` has the same path in the container. Miles then
uses port 30001: tunnel `-L 30001:127.0.0.1:30001` and `--rollout-external-engine-addrs 127.0.0.1:30001` (section 5).

## 5. Trainer side (GPU machine)

`execute_train` first kills every process named `sglang`, `ray`, `miles` or `redis` and restarts Ray
(`ray_backend/backend.py:105-125`, `:49-55`): run it only inside its own container, as below, on a machine with no other Ray.

```bash
# 0. on the host: engine port and shared folder, both over ssh (TRN2 = the ssh name of the trn2 host)
ssh -f -N -L 30000:127.0.0.1:30000 $TRN2
curl -sf 127.0.0.1:30000/health && echo tunnel ok || echo "STOP: no tunnel"
sudo mkdir -p /mnt/miles && sudo chown $(id -u):$(id -g) /mnt/miles
sshfs -o reconnect,allow_other $TRN2:/mnt/miles /mnt/miles      # allow_other needs user_allow_other in /etc/fuse.conf
touch /mnt/miles/delta/probe && ssh $TRN2 ls /mnt/miles/delta/probe && rm /mnt/miles/delta/probe || echo "STOP: not shared"
docker run --rm -it --gpus all --ipc=host --shm-size=32g --network=host -v /mnt/miles:/mnt/miles radixark/miles:latest /bin/bash
# 1. inside the container: Miles at 863ec92 (installation.md:50 and :107-111), model, data
# (record the image: on the host, docker inspect --format '{{index .RepoDigests 0}}' radixark/miles:latest)
cd /root/miles && git fetch origin && git checkout 863ec92c2870d1a03b859cebb7fe0dbdef6ef7a1 && pip install -e . --no-deps
cd /root && python3 -I -c "import miles; print(miles.__file__)"          # must print /root/miles/miles/__init__.py
hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --local-dir /root/models/Qwen3-0.6B
sha256sum /root/models/Qwen3-0.6B/*.safetensors                          # equal to the trn2 host
hf download --repo-type dataset zhuzilin/gsm8k --local-dir /root/datasets/gsm8k   # as the test's prepare() (test :21, base_backend.py:319-321)
python3 -c "import pandas as p; d=p.read_parquet('/root/datasets/gsm8k/train.parquet'); print(len(d), list(d.columns))"   # needs messages and label
# 2. the job (RUN as on the trn2 host)
RUN=1; export DELTA=/mnt/miles/delta LOCAL=/mnt/miles/local_run$RUN
export MILES_ARGS="--hf-checkpoint /root/models/Qwen3-0.6B --prompt-data /root/datasets/gsm8k/train.parquet --input-key messages --label-key label \
 --apply-chat-template --rollout-shuffle --rm-type math --num-rollout 0 --rollout-batch-size 32 --n-samples-per-prompt 8 \
 --rollout-max-response-len 512 --rollout-temperature 1 --global-batch-size 256 \
 --advantage-estimator grpo --kl-loss-coef 0.00 --kl-loss-type low_var_kl --kl-coef 0.00 --entropy-coef 0.00 --eps-clip 0.2 --eps-clip-high 0.28 \
 --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98 \
 --train-backend fsdp --actor-num-nodes 1 --actor-num-gpus-per-node 1 \
 --rollout-external-engine-addrs 127.0.0.1:30000 --rollout-num-gpus 4 --rollout-num-gpus-per-engine 4 \
 --update-weight-transfer-mode disk-delta --update-weight-disk-dir $DELTA --update-weight-local-checkpoint-dir $LOCAL \
 --update-weight-delta-checksum adler32 --pause-generation-mode retract \
 --ci-test --ci-disable-kl-checker --ci-disable-weight-update-checker --ci-disable-logprobs-checker --no-enable-sample-ownership-checker"
python3 -I /root/miles_trn2_launch.py 2>&1 | tee /root/miles_run$RUN.log; echo "exit ${PIPESTATUS[0]}"
```

`/root/miles_trn2_launch.py`, the call of `tests/e2e/fsdp/test_qwen3_0.6B_fsdp_disk_delta.py:89-94` plus the proxy lines
`:99-100`; nothing else in the test is set around the call except its wandb flags (`:83`, left out, not opened):

```python
import os
import miles.utils.external_utils.command_utils.legacy as U
for v in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
    os.environ.pop(v, None)
U.execute_train(train_args=os.environ["MILES_ARGS"], num_gpus_per_node=1, megatron_model_type=None,
                train_script="/root/miles/train_async.py")
```

Fields that matter here, and why (Miles `863ec92`):
- Source of the values: `tests/e2e/fsdp/test_qwen3_0.6B_fsdp_disk_delta.py:25-76`, except: `--num-rollout` (3 there, `:34`; set
  per step here), `--rollout-max-response-len` (1024 there, `:37`), over-sampling and the dynamic-sampling filter (`:39-40`) and
  `--sglang-enable-metrics` (`:64`) left out, `--rollout-num-gpus-per-engine` 1 there (`:64`; 4 here, the engine's TP), actor
  and rollout GPUs 2 and 2 there (`:68-69`); the external-engine, checksum, pause and three `--ci-disable-*` flags added.
- `train_script` is an absolute path: the job runs `python3 <train_script>` (`ray_backend/backend.py:75`) through
  `ray job submit` with no working directory (`ray_job.py:25-31`). A failed job makes the launcher raise (`check=True`,
  `command_utils/common.py:323-334`). The log is the launcher's output, which `ray job submit` follows.
- `num_gpus_per_node=1`: `ray start --num-gpus 1` (`backend.py:49-55`). `--rollout-num-gpus` reserves nothing with external
  engines: the placement group takes the trainer's GPUs only (`miles/ray/placement_group.py:142-146`).
- `--rollout-external-engine-addrs`: Miles starts no engine and reads `/server_info` of each address (`miles/utils/args/configs/rollout.py:227-239`; `external_engine_provider.py:221-252`).
- `$DELTA` must exist and be writable on the trainer (Miles writes it, `delta.py:177-178`, `:258-260`, `:349`); `$LOCAL` needs no
  folder there: Miles only sends the string (`delta.py:186`, `:381`, `:399`), and it is rollout-host-local (`rollout.py:310-316`).
- `--update-weight-delta-checksum adler32` (default `xxh3-128`, `rollout.py:337-348`): adler32 needs only zlib.
- `--pause-generation-mode retract` (the default, `rollout.py:192-204`): Miles flushes the cache before the reload only when
  the mode is not `in_place` (`delta.py:393-394`). With `in_place`, SGLang records the new weight version and then fails the
  call because the cache cannot be flushed while requests run (`python/sglang/srt/managers/scheduler_components/weight_updater.py:120-133`,
  `:152-158` at `43881a7`; read by code only).
- `--ci-test` adds the `/model_info` read-back (`torch_native/actor.py:382-385`), the weight-equality check through
  `POST /weights_checker` (snapshot and `reset_tensors` at engine start, compare after the first update; `arguments.py:1617-1623`,
  `server_cell.py:219-235`, `train_async.py:53-59`) and a 0.03 trainer-against-rollout logprob assert (`log_utils.py:297-300`).
  The last two are off here (`--ci-disable-weight-update-checker`, `--ci-disable-logprobs-checker`, `configs/ci.py:16-17`):
  `/weights_checker` never ran on a Neuron engine and `reset_tensors` scrambles its weights (`arguments.py:1628`), and 0.03 is
  a GPU-to-GPU threshold. The logprob difference is recorded instead (section 6).
- `--rollout-max-response-len 512` (1024 in the test): an assumption that a GSM8K prompt with the chat template plus 512 tokens
  fits the engine's context of 1024; the prompt length is not measured.

## 6. Check ladder

Today, off the device (CPU only, none of it evidence about hardware):
- the engine build of section 4 step 0 with its `sha256sum -c` (done once on 2026-11-29: it matches);
- the longest GSM8K prompt with the Qwen3 chat template, in tokens;
- what `POST /workers` of the `sglang_router` package checks;
- the shim and replay tests against `rl/selftest_fake_server.py`;
- a post-write hook script and its test, if sshfs is not allowed between the machines.

The first session runs a0, a and b; c and d only if b passes. A failed step ends the ladder; record it and stop.

| Step | Machine | Time | Pass |
|---|---|---|---|
| a0 | trn2 host | engine start: 265 s first, 139 s restart in 8.1 (PR 20 files); with PR 21 files unknown | `disaggregation_mode` is `null` or `regular` (`sglang_api_client.py:22-27`; a prefill or decode engine needs `--rollout-external-router-pd`, `external_engine_provider.py:258-264`); `internal_states[0].world_size` and `pp_size` present; `health_generate` 200; `output_token_logprobs` has up to 8 entries `[logprob <= 0, token_id, ...]`; `weight_version` present (its start value: not opened, record it) |
| a | trn2 host | replay unknown; the restart 139 s | summary row `miles_would_succeed: true` (`64_miles_replay.py:158`); `/model_info` gives version `1` |
| b | both | unknown, measured in the session | see below |
| c | both | unknown | job exits 0; a new `weight_v*` folder per update; one `train_rollout_logprob_abs_diff` per train step, min and max recorded |
| d | both | unknown | job exits 0; every version applied (`/model_info` gives the last version Miles sent); min and max of the difference recorded. No threshold: none exists for trn2, and the trn3 range in the pull request 20 text is not one |

```bash
# a0 (trn2 host)
curl -s 127.0.0.1:30000/server_info | python3 -c "import json,sys; d=json.load(sys.stdin); print(d.get('disaggregation_mode'), d['internal_states'][0].get('world_size'), d.get('pp_size'))"
curl -s -o /dev/null -w '%{http_code}\n' 127.0.0.1:30000/health_generate
IDS=$(docker exec sgn_miles python3 -c "from transformers import AutoTokenizer as T; print(T.from_pretrained('/models/Qwen3-0.6B')('What is 7 times 8?')['input_ids'])")
curl -s -X POST -H 'Content-Type: application/json' 127.0.0.1:30000/generate \
  -d '{"input_ids": '"$IDS"', "sampling_params": {"temperature": 1.0, "max_new_tokens": 8}, "return_logprob": true}'
# a (trn2 host, python3 of the host: the replay uses the standard library only)
python3 rl/64_miles_replay.py --base-url http://127.0.0.1:30000 --ckpt $LOCAL --source-dir $DELTA --baseline \
  --target-version 0 --weight-version 1 --results rl/data/<session>/a --tag n6a
curl -s 127.0.0.1:30000/model_info
# then a new run number: stop, new LOCAL, section 4 step 3 again (the /mnt/miles mount covers the new folder)
bash rl/srv_sglang_neuron.sh stop sgn_miles; RUN=2; export LOCAL=/mnt/miles/local_run$RUN; mkdir -p $LOCAL
```

The replay sends what Miles sends with the folders it is given: `--baseline` adds the first-update pull with
`target_version` 0, `--target-version 0` asks for no delta (none exists yet), `--weight-version 1` is the label of the reload
(`64_miles_replay.py:164-176`). It writes no delta files (`:12-14`), and Miles empties `$DELTA` at its start (`delta.py:176-178`).

Step b, `--num-rollout 0` in `MILES_ARGS` with the new `RUN`: the first update runs (`train_async.py:51`) and the generation of
rollout 0 is started (`:91`); no training step (the loop at `:92` is empty). No argument check refuses 0
(`arguments.py:1986-1990` only asks that it is set). Pass: the launcher prints `exit 0`, or it ends while rollout 0 is
still generating (which of the two: unknown); on the trn2 host `ls -ld --time-style=full-iso $DELTA/weight_v*` shows folders
written after the launch; `/model_info` gives the version Miles sent (`--ci-test` checks it); the a0 generate answers after it.

Steps c and d (`--num-rollout 2`, then 20): `grep -o 'train_rollout_logprob_abs_diff[^,}]*' /root/miles_run$RUN.log`. The value
is the mean over samples of the per-token `|trainer logprob - rollout logprob|` (`losses.py:353-367`), printed with each
train step (`log_utils.py:580`). A new `RUN` before every step (section 7, stale weights). Record each step's files under
`rl/data/<session>/` (AGENTS.md section 5).

## 7. Unknowns and trn3-only statements

| What | Where it is said | What to find out | How |
|---|---|---|---|
| Miles disk-delta works with SGLang-Neuron | pull requests 20 and 21 texts: Qwen3-4B TP4 and Qwen3-30B-A3B TP4/EP4 on trn3, torchtitan trainer | the same on trn2 with FSDP | hardware: steps b to d |
| Qwen3-4B update time, reload equality | pull request 20 text, trn3 | trn2 has 0.6B and 8B only ([RESULTS.md 8.1](../RESULTS.md#81-upstream-pr-20-on-its-own-branch)) | hardware |
| `/server_info` shape, `/health_generate`, `/generate` fields on a Neuron engine | Miles `external_engine_provider.py:221-235`, `generate_endpoint_utils.py:214-283` | the fields of step a0 | hardware: step a0 |
| sgl-router forwards to a Neuron engine | Miles always starts its own router (`ray/rollout/router_manager.py:33-37`) | what `POST /workers` checks | read the sglang_router package, then step b |
| Image and SGLang inside `radixark/miles:latest` against `863ec92` | the image tag is not pinned | whether `863ec92` runs in it | record the digest; step b |
| `/weights_checker` on a Neuron engine | SGLang `http_server.py:1589` | whether snapshot, reset and compare work | off in this recipe; after step d |
| Stale weights on a reused `$LOCAL` | pull request 21 `local_checkpoint.py:77-91`: a local version at or above the target is not patched again | traced from the code only | always a new `$LOCAL` |
| `continue_generation` calls `torch.cuda.empty_cache` | SGLang `scheduler.py:6369-6372`, `io_struct.py:2012` (`torch_empty_cache` defaults to true) | harmless in a Neuron process | hardware: step b |
| Pull request 20 does not drain device launches before the copy | pull request 20 `general_plugin.py:198-210` | safe under a retract pause | hardware: steps c, d |
| sshfs between the machines | not ours to decide | whether it is allowed and fast enough for 1.5 GB per update | the team hub; else the post-write hook (`rollout.py:349-359`, `def hook(args, version_dir, rollout_engines)`) |
| The trainer GPU | section 3 | which machine; its memory | the team hub |
| Pull and update time under Miles on trn2 | - | measured per step | hardware: steps b to d |
| trn2 host local disk and core count for the pull (pull request 21 uses up to 32 workers) | not in our records | where `$LOCAL` lives | hardware |

## 8. Not covered

- LoRA through Miles: disk-delta refuses it (`miles/utils/arguments.py:1657`); Miles's NCCL and CUDA IPC paths need a GPU
  process (`protocols/broadcast.py:121`, `protocols/cuda_ipc.py:189-190`). Miles's `http-lora` mode with `--http-lora-ship path` would send `POST /load_lora_adapter` with `upsert: true`
  (`protocols/http_lora.py:160-169`), a route and field not read on our engine.
- More than one engine, Miles's router policies, multi-node engines, PD disaggregation, pipeline or data parallel engines:
  pull request 20 reloads in place only with `pp_size` 1 and its text leaves data parallel out.
- Our engine switches (`RLKIT_SAMPLER_KERNEL`, `SGLANG_NEURON_LM_HEAD_PRETRANSPOSED`) and our `main` engine files: a reload with them on
  has never run ([RESULTS.md 9](../RESULTS.md#9-trn2-session-of-2026-11-26-pre-transposed-lm-head-on-main)), and the sampler
  kernel changes sampled sequences ([RESULTS.md 8.5](../RESULTS.md#85-sampler-kernel)), which would confound the first logprob
  baseline. One at a time, after step d.
- Models other than Qwen3-0.6B, the Megatron backend, async overlap tuning, checkpoint resume.
