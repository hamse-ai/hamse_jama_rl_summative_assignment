# Environment design and observation provenance

Hamse_Jama_rl_summative models a district referral coordinator who repeatedly chooses whether and how to dispatch one waiting referral. It is a synthetic logistics environment, not a clinical decision-support tool.

## Why this is a sequential RL problem

Each joint action changes persistent resources. Dispatch reserves a receiving bed and commits an ambulance for an outbound and return journey. Those resources remain unavailable while new patients arrive and other patients wait. A locally fast dispatch can therefore reduce options for a more urgent patient arriving shortly afterward. Arrivals, travel durations, and lengths of stay are stochastic, so the coordinator must learn a policy across repeated episodes rather than memorize a one-step mapping. Random, FIFO, urgency-first, and nearest-compatible policies provide simple baselines to check whether learning is useful.

## Episode and transition

- `reset(seed)` clears patient queues, hospital occupancy, reservations, ambulance assignments, metrics, and the clock; it creates one initial synthetic referral.
- An episode has at most 96 steps. Each step represents 15 minutes, for a 24-hour time limit.
- On each step the agent receives an 80-float observation and a separate 25-entry `info["action_mask"]`.
- Action 0 waits. Actions 1–24 jointly select one of four patient slots, one of three hospitals, and one of two ambulances.
- The mask permits dispatch only for waiting patients, an available ambulance, a compatible hospital with effective bed capacity, and a route expected to finish inside the horizon. Invalid actions are defensively penalized.
- A dispatch reserves a bed and starts a stochastic-duration transfer. Arrival moves the reservation to occupied capacity, rewards compatible delivery, and starts a stochastic stay. The ambulance returns after the journey and turnaround. Hospital stays release occupied beds; arriving referrals can enter active slots or the overflow queue.
- Gymnasium reports the time limit as `truncated=True`, not a natural terminal condition. Unresolved waiting or in-transit referrals are counted and penalized at the limit.

## Observation map

The vector is constructed in `environment/custom_env.py::_observation` and returned after reset and every step. Indices are zero-based and inclusive. All entries are `float32`, bounded in `[0, 1]`, and normalized as shown. Discrete states use one-hot flags.

| Indices | Features | Encoding and range | Source and update |
|---|---|---|---|
| 0–11, 12–23, 24–35, 36–47 | Four patient slots, 12 values each | `empty`, `waiting`, `in transit`; urgency / 3; elapsed wait / max wait; service bits `[surgery, transfusion, critical care]`; remaining trip time / episode steps; destination one-hot `[H1,H2,H3]` | Active patient records; requirements and urgency sampled at synthetic arrival; status, wait, travel, and destination updated each step. Empty slot is `[1,0,…,0]`. |
| 48–54, 55–61, 62–68 | Three hospitals, 7 values each | Free effective beds / base capacity; occupied / base capacity; reserved / base capacity; three service-capability bits; configured travel steps / episode steps | Configured hospital capabilities and travel; occupancy/reservations changed by arrivals, dispatches, and discharge; scheduled capacity outages affect free-bed value and action mask. |
| 69–70, 71–72 | Two ambulances, 2 values each | Availability bit; remaining return time / episode steps | Ambulance assignment and return clock. Availability includes scheduled outage windows. Updated each step. |
| 73 | Time remaining | Remaining steps / episode steps | Simulation clock; updated each step. |
| 74 | Active waiting count | Waiting patients / 4 active slots | Active queue state; excludes patients in transit and overflow; updated each step. |
| 75 | Overflow size | Queue length / overflow limit | Overflow queue; updated on arrivals and promotion to active slots. |
| 76 | Oldest overflow wait | Maximum overflow wait / max wait steps | Overflow patient records; updated each step. |
| 77 | Highest overflow urgency | Maximum urgency / 3 | Overflow patient records; updated on enqueue and promotion. |
| 78 | Referral count | Generated referrals / (`episode_steps + overflow_limit`) | Synthetic arrival counter; incremented when a referral is generated. |
| 79 | Completed transfers | Delivered referrals / (`episode_steps + overflow_limit`) | Successful compatible delivery counter; incremented at hospital arrival. |

The 25-action mask is separate from the 80-vector. Entry 0 (wait) is always valid. Each nonzero entry is decoded as patient slot, hospital, and ambulance; the mask is returned in `info` and used by all learned action selectors during collection and evaluation.

## Reward alignment and limits

The initial reward gives +1 for dispatch and +8 for compatible delivery, subtracts 0.05 × urgency for waiting per step, subtracts 0.02 per travel step, applies −4 × urgency for unresolved referrals at the horizon, and gives −1 for invalid actions. Urgency weights are 1, 2, and 3 for low, moderate, and high. No reward is given merely for using more resources. These are tunable research assumptions, not clinical outcome weights; the simulation makes no claim about mortality or treatment quality.

## Agent-input path

`MaternRouteEnv.reset/step` returns the 80-value NumPy observation. The training loops convert it to a float tensor; DQN masks invalid Q values before exploration or argmax, while policy-gradient loops pass the mask to TorchRL `MaskedCategorical` (with a PyTorch categorical fallback for offline Kaggle workers). The evaluator passes the identical observation and mask to loaded checkpoints. The WebSocket API serializes both as JSON for the Three.js interface.
