"""FastAPI WebSocket endpoint that streams project simulation snapshots."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from environment.scenarios import SCENARIOS
from environment.custom_env import MaternRouteEnv
from training.agents import load_agent
from training.evaluation import POLICIES

app = FastAPI(title="Hamse_Jama_rl_summative simulation")
MODEL_PATHS = {
    "dqn": Path("models/dqn/best.pt"),
    "reinforce": Path("models/pg/reinforce.pt"),
    "ppo": Path("models/pg/ppo.pt"),
    "a2c": Path("models/pg/a2c.pt"),
}


@app.get("/health")
async def health():
    return {"status": "ok", "scenarios": list(SCENARIOS), "policies": [*POLICIES, *MODEL_PATHS]}


@app.websocket("/ws/simulation")
async def simulation_socket(websocket: WebSocket):
    await websocket.accept()
    env: MaternRouteEnv | None = None
    policy = None
    policy_name = "urgency_first"
    scenario_name = "normal"
    info: dict = {}
    observation = None
    rng = np.random.default_rng()
    last_reward = 0.0
    last_action = 0
    episode_done = False
    try:
        await websocket.send_json({"type": "connected", "scenarios": list(SCENARIOS),
                                   "policies": [*POLICIES, *MODEL_PATHS]})
        while True:
            request = await websocket.receive_json()
            command = request.get("type")
            if command in {"start", "reset"}:
                scenario_name = request.get("scenario", "normal")
                policy_name = request.get("policy", "urgency_first")
                if scenario_name not in SCENARIOS:
                    await websocket.send_json({"type": "error", "message": "Unknown scenario"})
                    continue
                if policy_name in POLICIES:
                    policy = POLICIES[policy_name]
                elif policy_name in MODEL_PATHS:
                    model_path = MODEL_PATHS[policy_name]
                    if not model_path.is_file():
                        await websocket.send_json({"type": "error", "message": f"Checkpoint missing: {model_path}"})
                        continue
                    policy = load_agent(model_path, policy_name)
                else:
                    await websocket.send_json({"type": "error", "message": "Unknown policy"})
                    continue
                seed = int(request.get("seed", 7))
                rng = np.random.default_rng(seed + 1_000_003)
                env = MaternRouteEnv(SCENARIOS[scenario_name])
                observation, info = env.reset(seed=seed)
                episode_done = False
                last_reward, last_action = 0.0, 0
                await _send_state(websocket, env, info, policy_name, scenario_name, last_action, last_reward)
            elif command == "step":
                if env is None or policy is None:
                    await websocket.send_json({"type": "error", "message": "Start a simulation first"})
                    continue
                if episode_done:
                    await websocket.send_json({"type": "error", "message": "Episode ended; reset to start another"})
                    continue
                action = int(policy(observation, info["action_mask"], rng))
                observation, last_reward, terminated, truncated, info = env.step(action)
                last_action = action
                episode_done = terminated or truncated
                await _send_state(websocket, env, info, policy_name, scenario_name, last_action, last_reward,
                                  episode_done)
            else:
                await websocket.send_json({"type": "error", "message": "Use start, reset, or step"})
    except WebSocketDisconnect:
        if env is not None:
            env.close()


async def _send_state(websocket, env, info, policy_name, scenario_name, action, reward, done=False):
    await websocket.send_json({
        "type": "state", "scenario": scenario_name, "policy": policy_name,
        "observation": env._observation().tolist(), "action_mask": info["action_mask"].tolist(),
        "state": env.snapshot(), "action": action, "reward": reward, "done": done,
    })
