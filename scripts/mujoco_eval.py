"""MuJoCo baseline for the Gazebo evaluation: the same agent on the same starts, in the original
training environment, with or without the same safety rules in the loop.

Run from this repo's root with the Orbital-Inspection-and-Docking-RL virtual environment:
  ../Orbital-Inspection-and-Docking-RL/.venv/bin/python scripts/mujoco_eval.py monitor    results/mujoco_eval_monitor.csv
  ../Orbital-Inspection-and-Docking-RL/.venv/bin/python scripts/mujoco_eval.py no_monitor results/mujoco_eval_no_monitor.csv
"""
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/docking_policy_py/docking_policy_py"))
import safety_rules as S                                            # noqa: E402
from rl_docking import attitude as att                              # noqa: E402
from rl_docking.algos.ppo import PPOAgent                           # noqa: E402
from rl_docking.docking6_env import Docking6dofEnv                  # noqa: E402

RUN = ROOT.parent / "Orbital-Inspection-and-Docking-RL/results/runs/allaround_scocat_from_cat_sd0"
SEED0, EPISODES = 80000, 50                                         # the same starts as the Gazebo run

mode, out = sys.argv[1], sys.argv[2]
cfg = yaml.safe_load(open(RUN / "config.yaml"))
env = Docking6dofEnv(**cfg["eval_env_kwargs"])
agent = PPOAgent(20, 6, cfg, "cpu")
agent.load_state_dict(torch.load(RUN / "agent.pt", map_location="cpu"))
agent.eval()

rows = []
for seed in range(SEED0, SEED0 + EPISODES):
    obs, _ = env.reset(seed=seed)
    steps, overrides = 0, 0
    while True:
        a = np.clip(agent.act(obs, deterministic=True), -1, 1)
        if mode == "monitor":                                       # same check as the ROS node
            s = env.sim
            R = att.quat_to_matrix(s.q_c)
            hard, _ = S.check(s.pos, R, s.vel, s.omega_c, 0.0, R @ (a[:3] * env.u_max))
            if hard:                                                # brake, keep the agent's torque
                a[:3] = S.brake_force(s.vel, R) / (env.u_max * s.chaser_mass)
                overrides += 1
        obs, _, term, trunc, info = env.step(a)
        steps += 1
        if term or trunc:
            outcome = ("docked" if info["success"] else "crash" if info["crash"]
                       else "out_of_bounds" if info["out_of_bounds"] else "timeout")
            rows.append(dict(seed=seed, outcome=outcome, time_s=steps,
                             fuel_cm_s=round(100 * info["fuel"], 2),
                             lateral_cm=round(100 * info["lateral"], 2),
                             closing_cm_s=round(100 * info["closing_speed"], 3), overrides=overrides))
            break

with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(mode, dict(Counter(r["outcome"] for r in rows)))
