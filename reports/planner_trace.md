# Planner replay trace (Spec 09)

**[measured]** by `scripts/run_planner_replay.py` with the fine-tuned checkpoint `outputs/finetune_full/best/pretrained_model` on mps (60.2 s). Full machine-readable trace: `reports/planner_trace.jsonl`; summary: `results/planner/replay_summary.json`.

> **What this shows:** the instruction -> plan -> subtask -> policy-call data flow and its contracts. Each subtask runs on a *recorded* TEST episode of its task; System 1 is called every 50 frames on the recorded observation and its chunk is **not executed**. Conditions are evaluated on the recorded demonstration. **No task completion, no closed loop.** Multi-object requests replay a separate recording per subtask, not one continuous scene.

---

## Request: "pick up the ketchup and place it in the basket"

**Planner:** deterministic — valid plan

```json
{
 "task": "pick up the ketchup and place it in the basket",
 "subtasks": [
  {
   "skill": "pick_and_place_in_basket",
   "instruction": "pick up the ketchup and place it in the basket",
   "precondition": [
    "gripper_open",
    "object_visible"
   ],
   "postcondition": [
    "arm_moved",
    "release_commanded",
    "execution_consistent",
    "object_in_basket"
   ],
   "max_steps": 280
  }
 ]
}
```

### Subtask 0: `pick up the ketchup and place it in the basket`

Replayed on TEST episode 809 (recorded task: "pick up the ketchup and place it in the basket"), 141 frames.

| precondition | status | evidence |
|---|---|---|
| `gripper_open` | **PASS** | finger gap 0.0776 m at start frame (threshold 0.068) |
| `object_visible` | **UNVERIFIABLE** | needs camera images, object detector: no object detector or scene annotation in our data |

| frame | inputs → System 1 | output chunk | gripper mean | MAE vs recorded | s |
|---|---|---|---|---|---|
| 0 | state [8], image [3, 256, 256], image2 [3, 256, 256] | [50, 7] first [0.331, -0.5448, 0.029]… | -0.88 | 0.072 | 1.15 |
| 50 | state [8], image [3, 256, 256], image2 [3, 256, 256] | [50, 7] first [0.1659, -0.0367, 0.2015]… | +0.99 | 0.057 | 0.89 |
| 100 | state [8], image [3, 256, 256], image2 [3, 256, 256] | [50, 7] first [0.0734, 0.8863, 0.0673]… | +0.23 | 0.114 | 0.93 |

Outcome predictor (Spec 08 MLP, threshold 4.41): 1 of 139 recorded steps flagged [43]; max score 5.031.

| postcondition | status | evidence |
|---|---|---|
| `arm_moved` | **PASS** | eef path 1.189 m (min 0.1) |
| `release_commanded` | **PASS** | last gripper command -1 |
| `execution_consistent` | **PASS** | 0.7% of 139 steps above 4.41 |
| `object_in_basket` | **UNVERIFIABLE** | needs object pose, basket pose: no object/basket state in the dataset |

**Subtask status: VERIFIED_PARTIALLY (no verifiable check failed; some conditions unverifiable)**

---

## Request: "put the milk in the basket"

**Planner:** deterministic — valid plan

```json
{
 "task": "put the milk in the basket",
 "subtasks": [
  {
   "skill": "pick_and_place_in_basket",
   "instruction": "pick up the milk and place it in the basket",
   "precondition": [
    "gripper_open",
    "object_visible"
   ],
   "postcondition": [
    "arm_moved",
    "release_commanded",
    "execution_consistent",
    "object_in_basket"
   ],
   "max_steps": 280
  }
 ]
}
```

### Subtask 0: `pick up the milk and place it in the basket`

Replayed on TEST episode 851 (recorded task: "pick up the milk and place it in the basket"), 137 frames.

| precondition | status | evidence |
|---|---|---|
| `gripper_open` | **PASS** | finger gap 0.0776 m at start frame (threshold 0.068) |
| `object_visible` | **UNVERIFIABLE** | needs camera images, object detector: no object detector or scene annotation in our data |

| frame | inputs → System 1 | output chunk | gripper mean | MAE vs recorded | s |
|---|---|---|---|---|---|
| 0 | state [8], image [3, 256, 256], image2 [3, 256, 256] | [50, 7] first [0.3745, -0.1831, 0.0907]… | -1.10 | 0.097 | 0.89 |
| 50 | state [8], image [3, 256, 256], image2 [3, 256, 256] | [50, 7] first [-0.1754, 0.0849, 0.1445]… | +1.02 | 0.047 | 0.90 |
| 100 | state [8], image [3, 256, 256], image2 [3, 256, 256] | [50, 7] first [0.0899, 0.8998, 0.0473]… | +0.10 | 0.051 | 0.88 |

Outcome predictor (Spec 08 MLP, threshold 4.41): 0 of 135 recorded steps flagged []; max score 3.262.

| postcondition | status | evidence |
|---|---|---|
| `arm_moved` | **PASS** | eef path 1.157 m (min 0.1) |
| `release_commanded` | **PASS** | last gripper command -1 |
| `execution_consistent` | **PASS** | 0.0% of 135 steps above 4.41 |
| `object_in_basket` | **UNVERIFIABLE** | needs object pose, basket pose: no object/basket state in the dataset |

**Subtask status: VERIFIED_PARTIALLY (no verifiable check failed; some conditions unverifiable)**

---

## Request: "put the alphabet soup and the butter in the basket"

**Planner:** deterministic — valid plan

```json
{
 "task": "put the alphabet soup and the butter in the basket",
 "subtasks": [
  {
   "skill": "pick_and_place_in_basket",
   "instruction": "pick up the alphabet soup and place it in the basket",
   "precondition": [
    "gripper_open",
    "object_visible"
   ],
   "postcondition": [
    "arm_moved",
    "release_commanded",
    "execution_consistent",
    "object_in_basket"
   ],
   "max_steps": 280
  },
  {
   "skill": "pick_and_place_in_basket",
   "instruction": "pick up the butter and place it in the basket",
   "precondition": [
    "gripper_open",
    "object_visible"
   ],
   "postcondition": [
    "arm_moved",
    "release_commanded",
    "execution_consistent",
    "object_in_basket"
   ],
   "max_steps": 280
  }
 ]
}
```

### Subtask 0: `pick up the alphabet soup and place it in the basket`

Replayed on TEST episode 813 (recorded task: "pick up the alphabet soup and place it in the basket"), 155 frames.

| precondition | status | evidence |
|---|---|---|
| `gripper_open` | **PASS** | finger gap 0.0776 m at start frame (threshold 0.068) |
| `object_visible` | **UNVERIFIABLE** | needs camera images, object detector: no object detector or scene annotation in our data |

| frame | inputs → System 1 | output chunk | gripper mean | MAE vs recorded | s |
|---|---|---|---|---|---|
| 0 | state [8], image [3, 256, 256], image2 [3, 256, 256] | [50, 7] first [0.1365, -0.0835, 0.1256]… | -1.11 | 0.096 | 0.90 |
| 50 | state [8], image [3, 256, 256], image2 [3, 256, 256] | [50, 7] first [-0.5806, 0.1725, -0.7348]… | +0.74 | 0.098 | 0.89 |
| 100 | state [8], image [3, 256, 256], image2 [3, 256, 256] | [50, 7] first [0.1921, 0.8046, 0.2022]… | +0.44 | 0.054 | 0.89 |
| 150 | state [8], image [3, 256, 256], image2 [3, 256, 256] | [50, 7] first [-0.0426, 0.0595, -0.0505]… | -0.97 | 0.043 | 0.89 |

Outcome predictor (Spec 08 MLP, threshold 4.41): 2 of 153 recorded steps flagged [55, 57]; max score 5.852.

| postcondition | status | evidence |
|---|---|---|
| `arm_moved` | **PASS** | eef path 1.277 m (min 0.1) |
| `release_commanded` | **PASS** | last gripper command -1 |
| `execution_consistent` | **PASS** | 1.3% of 153 steps above 4.41 |
| `object_in_basket` | **UNVERIFIABLE** | needs object pose, basket pose: no object/basket state in the dataset |

**Subtask status: VERIFIED_PARTIALLY (no verifiable check failed; some conditions unverifiable)**

### Subtask 1: `pick up the butter and place it in the basket`

Replayed on TEST episode 827 (recorded task: "pick up the butter and place it in the basket"), 156 frames.

| precondition | status | evidence |
|---|---|---|
| `gripper_open` | **PASS** | finger gap 0.0776 m at start frame (threshold 0.068) |
| `object_visible` | **UNVERIFIABLE** | needs camera images, object detector: no object detector or scene annotation in our data |

| frame | inputs → System 1 | output chunk | gripper mean | MAE vs recorded | s |
|---|---|---|---|---|---|
| 0 | state [8], image [3, 256, 256], image2 [3, 256, 256] | [50, 7] first [0.1089, 0.0823, 0.139]… | -1.08 | 0.076 | 0.96 |
| 50 | state [8], image [3, 256, 256], image2 [3, 256, 256] | [50, 7] first [-0.4525, -0.2287, -0.5257]… | +0.95 | 0.100 | 0.89 |
| 100 | state [8], image [3, 256, 256], image2 [3, 256, 256] | [50, 7] first [0.1037, 0.7945, 0.1122]… | +0.90 | 0.137 | 0.89 |
| 150 | state [8], image [3, 256, 256], image2 [3, 256, 256] | [50, 7] first [0.0532, -0.037, 0.003]… | -1.05 | 0.081 | 0.89 |

Outcome predictor (Spec 08 MLP, threshold 4.41): 1 of 154 recorded steps flagged [52]; max score 4.541.

| postcondition | status | evidence |
|---|---|---|
| `arm_moved` | **PASS** | eef path 1.302 m (min 0.1) |
| `release_commanded` | **PASS** | last gripper command -1 |
| `execution_consistent` | **PASS** | 0.6% of 154 steps above 4.41 |
| `object_in_basket` | **UNVERIFIABLE** | needs object pose, basket pose: no object/basket state in the dataset |

**Subtask status: VERIFIED_PARTIALLY (no verifiable check failed; some conditions unverifiable)**

---

## Request: "pick up the banana"

**Planner:** deterministic — NO PLAN

**Rejected, nothing executed.** object 'banana' is not in the skill registry; known: ['alphabet soup', 'bbq sauce', 'butter', 'chocolate pudding', 'cream cheese', 'ketchup', 'milk', 'orange juice', 'salad dressing', 'tomato sauce']

---

## Request: "put the ketchup in the fridge"

**Planner:** deterministic — NO PLAN

**Rejected, nothing executed.** object 'ketchup in the fridge' is not in the skill registry; known: ['alphabet soup', 'bbq sauce', 'butter', 'chocolate pudding', 'cream cheese', 'ketchup', 'milk', 'orange juice', 'salad dressing', 'tomato sauce']

---

## Request: "put the milk in the basket"

**Planner:** deterministic (fallback after 2 invalid LLM outputs) — valid plan
- planner output attempt 0: `{"task": "put the milk in the basket", "subtasks": [{"skill": "pick_and_place_in_basket", "instruction": "carefully grab the milk carton and drop it in the bask...` → invalid: subtasks.0: Value error, instruction not in the skill registry (out of vocabulary): 'carefully grab the milk carton and drop it in the basket'
- planner output attempt 1: `{"task": "put the milk in the basket", "subtasks": [{"skill": "pick_and_place_in_basket", "instruction": "carefully grab the milk carton and drop it in the bask...` → invalid: subtasks.0: Value error, instruction not in the skill registry (out of vocabulary): 'carefully grab the milk carton and drop it in the basket'

```json
{
 "task": "put the milk in the basket",
 "subtasks": [
  {
   "skill": "pick_and_place_in_basket",
   "instruction": "pick up the milk and place it in the basket",
   "precondition": [
    "gripper_open",
    "object_visible"
   ],
   "postcondition": [
    "arm_moved",
    "release_commanded",
    "execution_consistent",
    "object_in_basket"
   ],
   "max_steps": 280
  }
 ]
}
```

### Subtask 0: `pick up the milk and place it in the basket`

Replayed on TEST episode 851 (recorded task: "pick up the milk and place it in the basket"), 137 frames.

| precondition | status | evidence |
|---|---|---|
| `gripper_open` | **PASS** | finger gap 0.0776 m at start frame (threshold 0.068) |
| `object_visible` | **UNVERIFIABLE** | needs camera images, object detector: no object detector or scene annotation in our data |

| frame | inputs → System 1 | output chunk | gripper mean | MAE vs recorded | s |
|---|---|---|---|---|---|
| 0 | state [8], image [3, 256, 256], image2 [3, 256, 256] | [50, 7] first [0.3745, -0.1831, 0.0907]… | -1.10 | 0.097 | 0.89 |
| 50 | state [8], image [3, 256, 256], image2 [3, 256, 256] | [50, 7] first [-0.1754, 0.0849, 0.1445]… | +1.02 | 0.047 | 0.89 |
| 100 | state [8], image [3, 256, 256], image2 [3, 256, 256] | [50, 7] first [0.0899, 0.8998, 0.0473]… | +0.10 | 0.051 | 0.89 |

Outcome predictor (Spec 08 MLP, threshold 4.41): 0 of 135 recorded steps flagged []; max score 3.262.

| postcondition | status | evidence |
|---|---|---|
| `arm_moved` | **PASS** | eef path 1.157 m (min 0.1) |
| `release_commanded` | **PASS** | last gripper command -1 |
| `execution_consistent` | **PASS** | 0.0% of 135 steps above 4.41 |
| `object_in_basket` | **UNVERIFIABLE** | needs object pose, basket pose: no object/basket state in the dataset |

**Subtask status: VERIFIED_PARTIALLY (no verifiable check failed; some conditions unverifiable)**

---

## Does System 1 follow System 2's instruction? (probe)

Frame 0 of the first TEST episode of each task, same noise; the policy gets the recording's own instruction, then the next task's instruction. MAE vs the recorded actions (raw units):

| episode | recorded task | other instruction | MAE right | MAE other | MAE between chunks |
|---|---|---|---|---|---|
| 832 | orange juice | ketchup | 0.075 | 0.103 | 0.078 |
| 809 | ketchup | cream cheese | 0.072 | 0.118 | 0.079 |
| 982 | cream cheese | bbq sauce | 0.103 | 0.102 | 0.026 |
| 896 | bbq sauce | alphabet soup | 0.072 | 0.119 | 0.078 |
| 813 | alphabet soup | milk | 0.096 | 0.116 | 0.033 |
| 851 | milk | salad dressing | 0.097 | 0.134 | 0.078 |
| 865 | salad dressing | butter | 0.068 | 0.156 | 0.112 |
| 827 | butter | tomato sauce | 0.076 | 0.124 | 0.114 |
| 830 | tomato sauce | chocolate pudding | 0.069 | 0.124 | 0.107 |
| 1081 | chocolate pudding | orange juice | 0.068 | 0.121 | 0.096 |

The right instruction gives the lower error in 9 of 10 episodes. The instruction changes the chunk, so System 2's choice matters to System 1. n = 10 single frames: an observation, not a measured effect size.

