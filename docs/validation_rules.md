# Validation rules (Spec 03)

Implemented in `robotboot/data/validate.py` (one pure function per rule; thresholds in `Thresholds`),
run by `python scripts/validate_dataset.py`. Corruption tests: `tests/test_validation.py`.

- **ERROR**: the episode must not be trained on. It is excluded from `splits.json`, with the reason.
- **WARNING**: a human should review it. The episode stays usable by default.

Neither severity deletes, repairs, interpolates or fills anything.

Reference measurements come from Spec 02 (`reports/dataset_inspection.json`) for LIBERO-Object
(454 episodes, labeled fps = 10, so 1/fps = 0.1 s).

## Threshold sources
| Symbol | Value | Where it comes from |
|---|---|---|
| `tol` | 1e-4 s (= 0.1 % of 1/fps) | LeRobot's own `tolerance_s` default (`lerobot/datasets/lerobot_dataset.py`). Its video loader raises `FrameTimestampError` for a frame further than this (`datasets/video_utils.py`). Using the same number means "flagged" equals "LeRobot would refuse it". Spec 02 measured worst cases of 1.5e-6 s (intervals) and 7.6e-7 s (video), both float32 rounding and 65× / 130× below `tol` |
| `noise` | 1e-5 s | Video offset above float32 rounding. The measured maximum is 7.6e-7 s, so this is 13× headroom and still 10× below `tol` |
| robust z | 3.5 | Iglewicz & Hoaglin (1993) modified z-score `0.6745·(x − median)/MAD`, recommended outlier cut 3.5. Median and MAD are not pulled by the outliers we are hunting (a mean/std test is) |
| bounds | [−1, 1] | LeRobot's LIBERO env `action_space = Box(-1, 1, (7,))` (`lerobot/sim/integrations/libero.py` lines 131–133, 290–292). This is the documented range the simulator accepts |

## Rules
| rule_id | Severity | What it checks | Detection method | Threshold | Justification |
|---|---|---|---|---|---|
| E01 | ERROR | action dimension ≠ expected | `action.shape[1]` vs `configs/dataset.yaml expected.action_dim` | ≠ 7 | the policy's output head and the simulator need exactly 7 numbers |
| E02 | ERROR | state dimension ≠ expected | `state.shape[1]` vs `expected.state_dim` | ≠ 8 | the input projection and normalization stats assume 8 |
| E03 | ERROR | NaN or inf in state or action | `~np.isfinite` | any | one NaN poisons the loss and normalization stats |
| E04 | ERROR | missing/empty instruction | `task` is None or whitespace | any | SmolVLA conditions on the text; no text = no task |
| E05 | ERROR | timestamps non-monotonic or duplicated | `diff(timestamp) <= 0` | any | time order defines action chunks; LeRobot also requires increasing frames |
| E06 | ERROR | camera stream missing or undecodable | episode has no video segment for an expected camera, or decoding raises | any | the model needs both camera inputs |
| E07 | ERROR | action outside documented hard bounds | `action < −1` or `> 1` | any | the simulator's action space; outside it the controller clips, so the label lies |
| E08 *(added)* | ERROR | video frames misaligned or dropped | decode frames with LeRobot's rule (`index = round(t·fps)`), compare pts with table time; compare video segment frame count with table rows | any frame `> tol`, or segment shorter than table | LeRobot raises on exactly these frames during training. A loss of even one frame is fatal for that sample, so it is an ERROR, not "a few allowed" |
| E09 *(added)* | ERROR | task not in the configured suite, or several tasks in one episode | `task_index ∉ expected task_indices` | any | guards against wrong episode ranges (the repo holds 4 suites) |
| E10 *(added)* | ERROR | episode boundary broken | `frame_index ≠ 0..n−1`, metadata length ≠ rows, or < 2 frames | any | Spec 03: "preserve boundaries"; a gap means table rows are missing |
| W01 | WARNING | inter-frame interval jitter | `|diff(t) − 1/fps|` on positive steps | `> tol` (1e-4 s) | same tolerance LeRobot applies. Spec 02 max 1.5e-6 s. Bigger jitter is suspicious but still loadable |
| W02 | WARNING | video loadable but imperfect | max |offset| in `(noise, tol]`, or video segment *longer* than table | > 1e-5 s, or ≥ 1 extra frame | real drift that has not reached LeRobot's limit yet; extra frames are never requested |
| W03 | WARNING | episode length outlier | modified z of length **within its task** | |z| > 3.5 | tasks differ in length (task medians 128–158 frames), so pooling would flag tasks rather than episodes |
| W04 | WARNING | action near bounds for a sustained run | `|a_i| ≥ 0.9·bound` on dims 0–5 (not the binary gripper) | ≥ 10 consecutive frames (1.0 s) | a full second pinned near the limit suggests the operator wanted more than the device gave (clipping). The teleop device saturates at 0.9375 (Spec 02 max) |
| W05 | WARNING | constant dimension (dead sensor) | `max − min` per dim over the episode | ≤ 1e-8 | Spec 02: every real dim has ≥ 63,939 unique state values (actions ≥ 275, gripper 2); an exactly flat line is not physical |
| W06 | WARNING | very low total motion (idle or failed demo) | end-effector path length `Σ|Δ eef xyz|`, modified z within task | z < −3.5 | measured task medians 1.0–1.36 m with MAD 0.03–0.05 m, so the cut sits 0.16–0.27 m below the task median |
| W07 | WARNING | near-duplicate episode | state+action trajectory resampled to 32 points, each dim ÷ its global std, RMS distance to the nearest other episode | distance ≤ 1e-9, or modified z of nearest-neighbour distance < −3.5 | copies inflate the dataset and can leak across splits. Real nearest-neighbour distances: median 0.535, MAD 0.065, min 0.340, so the cut is ≈ 0.20. A copy with 0.1 mm noise is caught (test) |
| W08 *(added)* | WARNING | gripper action not binary | action[6] ∉ {−1, +1} | any | Spec 02 measured exactly 2 values. A third value means a different gripper convention |

## Video sync method
- Every frame of both cameras is decoded (133,968 frames in about 70 s on the M1), so nothing is
  sampled. `--video-frames N` switches to first + last + N random frames per episode.
- Frames are picked exactly as LeRobot does: `round((from_timestamp + t)·average_fps)`.
- **Constant clock offset** = the median signed offset per episode and camera (reported).

## Results on LIBERO-Object (measured, `reports/validation_summary.md`)
**0 ERRORs: all 454 episodes are valid.** 128 episodes carry warnings only:

**W04, 109 episodes.**
- 101 of them are on `action[2]` (the z/up-down axis): operators held the vertical command at the
  device maximum (0.9375) for ≥ 1 s while lifting or lowering.
- This is a property of the teleoperation device, not corruption.
- The episodes are kept.
- Consequence for training: the policy sees saturated z commands often (4.6 % of all frames sit exactly at 0.9375).

**W03, 22 episodes.**
- These are long for their task (up to 254 vs a task median of 133 frames).
- Frame strips and finger traces (`reports/figures/validation/frames_ep866.png`,
  `state_trajectories_task20.png`) show retries: grasp, miss, re-grasp.
- They are kept as valid demonstrations of recovery.

## Not covered (known limits)
- **Image content:** no check for black, frozen or occluded frames. Only timing and decodability are
  checked.
- **Duplicates judged from motion only:** W07 compares state+action, not images. Two episodes with the
  same motion but different scenes would be flagged (a false alarm a human resolves). A duplicated
  video with different motion would not be flagged.
- **No session metadata in LIBERO:** leakage between correlated consecutive demos cannot be ruled
  out (see `splits.json` method).
