# SmolVLA (`lerobot/smolvla_base`) — input/output contract

Pinned: policy `lerobot/smolvla_base@5e8d12a6`, backbone `HuggingFaceTB/SmolVLM2-500M-Video-Instruct@4cde9d20`,
`lerobot==0.7.0`, `transformers==5.22.2`, `torch==2.15.0` (see `configs/checkpoint.yaml`, `docs/env_versions.txt`).

Source paths below are relative to `.venv/lib/python3.12/site-packages/lerobot/`.
"ckpt config" = the checkpoint's `config.json` (dumped in full to `docs/smolvla_config.json`).
Every value here was read from source or the checkpoint files, or **measured** by `scripts/verify_model.py`.

## 1. How to call it (the only supported path)

```python
from robotboot.model import load_policy
L = load_policy(device="mps")                      # policy + saved pre/post-processors, all pinned
batch = L.preprocessor(obs)                         # obs = flat dict, see §2
chunk = L.policy.predict_action_chunk(batch)        # (B, 50, 6), see §3
actions = L.postprocessor(chunk)                    # unnormalize + move to CPU, see §4 caveat
```

Same order LeRobot's own evaluator uses: `scripts/lerobot_eval.py:306-330`.
Preprocessor steps, in order (`policies/smolvla/processor_smolvla.py:63-81`, ckpt `policy_preprocessor.json`):
rename observations (empty map) → add batch dim → append `"\n"` to task → tokenize → move to device → normalize.
Postprocessor: unnormalize → move to CPU.

## 2. Inputs

| Input | Key | Shape / dtype / range | Handling | Source |
|---|---|---|---|---|
| Camera images | `observation.images.camera1`, `camera2`, `camera3` | `(3, H, W)` float32 in [0, 1] (uint8 also accepted, divided by 255). Declared shape `(3, 256, 256)` | Resized **keeping aspect ratio** to fit 512×512 (bilinear), padded **left/top** with black, then scaled to [-1, 1] for SigLIP. A 256×256 input is upsampled to 512×512 with no padding; 640×480 would become 512×384 + 128 px top padding | ckpt config `input_features`, `resize_imgs_with_padding: [512,512]`; `modeling_smolvla.py:385-433`; `policies/common/vla_utils.py:218-242` |
| Number of cameras | — | 1 to 3 | Missing camera keys are **skipped** (no placeholder image, since `empty_cameras: 0`); at least one is required or it raises | `modeling_smolvla.py:391-397, 424-432`; ckpt config `empty_cameras: 0` |
| Camera names | must be exactly `camera1..3` | — | Dataset camera names must be mapped (e.g. LeRobot `--rename_map`). Which physical view each slot meant during pretraining is **not documented in the checkpoint**; the v0.7.0 docs example maps `top→camera1`, `wrist→camera2` | `docs/source/smolvla.mdx` (tag v0.7.0), "Finetune" section |
| Robot state | `observation.state` | `(6,)` float32 | Zero-padded on the right to `max_state_dim = 32`, then a linear `state_proj` (32 → VLM width). Only the last timestep is used (`n_obs_steps: 1`) | ckpt config; `modeling_smolvla.py:462-466`; `policies/common/vla_utils.py:116-128` |
| Instruction | `task` (str, or list[str] when batched) | text | `"\n"` appended, tokenized with the SmolVLM2 tokenizer, padded to **exactly 48 tokens**; longer text is **truncated silently**. Measured: "Pick up the cube and place it in the box." = 12 tokens | ckpt `policy_preprocessor.json` (tokenizer step: `max_length 48`, `padding max_length`, `truncation true`); `processor/tokenizer_processor.py:206-207` |
| Batch dim | — | — | Added by the preprocessor to unbatched tensors and a bare `task` string | `processor/batch_processor.py:106-118, 160-163` |

After preprocessing (measured, synthetic input, `scripts/verify_model.py`):
`observation.state (1,6) float32`, `observation.images.cameraN (1,3,256,256) float32`,
`observation.language.tokens (1,48) int64`, `observation.language.attention_mask (1,48) bool`, all on `mps`.

## 3. Outputs

| Item | Value | Source |
|---|---|---|
| `predict_action_chunk(batch)` | `(B, chunk_size=50, action_dim=6)` float32. The model predicts 32-dim actions; padding columns are dropped to the action feature dim (6) | `modeling_smolvla.py:226, 240-254`; measured `(1, 50, 6)` |
| `select_action(batch)` | One action `(B, 6)`. Refills a queue with `n_action_steps = 50` actions only when it is empty, i.e. re-plans every 50 steps | `modeling_smolvla.py:256-285` |
| Generation | Flow matching, `num_steps = 10` Euler denoising steps from Gaussian noise of shape `(B, 50, 32)`. **Stochastic**: pass `noise=` or seed the global torch RNG for repeatable output | ckpt config `num_steps: 10`; `modeling_smolvla.py:776-800` |
| Training loss masking | Loss is cut to the real action dims (6) **before** averaging, so padded dims 6–31 do not contribute; out-of-episode steps are masked via `action_is_pad` | `modeling_smolvla.py:325-331` |

## 4. Normalization  <a id="normalization"></a>

Config says STATE and ACTION use `MEAN_STD`, images `IDENTITY` (ckpt config `normalization_mapping`).
**But the checkpoint's saved stats have no `observation.state` or `action` entries.** They hold only
`so100.buffer.action.{mean,std}`, `so100-red.buffer.action.*` and `so100-blue.buffer.action.*`
(read from `policy_preprocessor_step_5_normalizer_processor.safetensors`). The normalizer returns any
feature without stats **unchanged** (`processor/normalize_processor.py:333`).

Consequence (measured via `robotboot.model.stats_coverage`): with the shipped processors,
state goes into the model raw, and the output actions are returned **in the model's normalized
space, not in joint units**. The `(1, 50, 6)` output in Spec 01 is therefore shape-correct but its
scale is not meaningful. `tests/test_model_load.py` asserts this so we notice if it changes.

Resolution is deferred to Spec 05/06 (it needs a dataset): pass train-split dataset stats to the
processors (`make_pre_post_processors(..., dataset_stats=...)` / normalizer overrides;
`policies/factory.py:158-215`, `processor/normalize_processor.py:194-215`) and document the choice.
The normalizer's saved image keys (`observation.image`, `image2`, `image3`) also differ from the
policy's `camera1..3`; harmless only because images use IDENTITY.

## 5. Fine-tuning defaults (what trains)

| Field | Value | Effect | Source |
|---|---|---|---|
| `freeze_vision_encoder` | true | SigLIP vision tower frozen, kept in eval mode | `smolvlm_with_expert.py:152-156, 193-197` |
| `train_expert_only` | true | Whole VLM (vision, connector, text layers, lm_head) frozen | `smolvlm_with_expert.py:157-160` |
| `train_state_proj` | true | `state_proj` trainable | `modeling_smolvla.py:594-596` |
| `num_vlm_layers` | 16 | Only the first 16 text layers of SmolVLM2 are kept | `smolvlm_with_expert.py:102-104` |
| Optimizer / schedule | AdamW lr 1e-4, betas (0.9, 0.95), wd 1e-10, clip 10; cosine, warmup 1000, decay 30000 → 2.5e-6 | | ckpt config; `configuration_smolvla.py:135-151` |

Parameter counts (measured, `docs/param_counts.json`):

| Component | Params | Trainable |
|---|---:|---:|
| Vision encoder (SigLIP) | 86,433,024 | 0 |
| Vision connector | 11,796,480 | 0 |
| VLM text layers (16) | 204,626,880 | 0 |
| VLM lm_head | 47,308,800 | 0 |
| Action expert | 98,245,840 | 98,245,840 |
| state_proj / action_in_proj / action_out_proj | 31,680 / 23,760 / 23,072 | all |
| action_time_mlp_in / _out | 1,037,520 / 519,120 | all |
| **Total** | **450,046,176** | **99,880,992 (22.2%)** |

Weights load as bf16 (446.8M params) plus fp32 (3.27M); the VLM is created in bf16
(`smolvlm_with_expert.py:92-96`). Measured MPS allocation after load: 0.92 GB.

## 6. Other config fields

`chunk_size 50`, `n_action_steps 50`, `max_state_dim 32`, `max_action_dim 32`, `tokenizer_max_length 48`,
`attention_mode cross_attn`, `self_attn_every_n_layers 2`, `expert_width_multiplier 0.75`,
`load_vlm_weights true` (makes the loader fetch the 2 GB backbone, then overwrite it with checkpoint
weights), `adapt_to_pi_aloha false`, `use_cache true`, `compile_model false` (all ckpt config).

## 7. Latency (measured, `docs/latency_baseline.json`)

M1 MacBook Air, MPS, batch 1, one 50-step chunk per call, synthetic input, 3 warm-up + 30 timed calls,
`torch.mps.synchronize()` around the model. Warm end-to-end: **p50 1.155 s, p95 1.189 s**.
Cold first call varied between runs: 3.88 s and 1.85 s. Preprocessing and postprocessing add about 3 ms.
