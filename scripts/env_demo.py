#!/usr/bin/env python3
"""Stage 5: check the Gymnasium env and run one random and one scripted episode (no training)."""
import json
import sys
import time
from pathlib import Path
import numpy as np
from gymnasium.utils.env_checker import check_env

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ocd_lap.car_setup import Setup     # noqa: E402
from ocd_lap.env import OCDRacingEnv, ScriptedPolicy  # noqa: E402


def episode(env, policy, seed):
    obs, _ = env.reset(seed=seed, options={'setup': Setup()})
    total, steps, start = 0., 0, time.monotonic()
    while True:
        obs, reward, terminated, truncated, info = env.step(policy(obs))
        total, steps = total + reward, steps + 1
        if terminated or truncated:
            return dict(steps=steps, return_=round(total, 3), terminated=terminated,
                        truncated=truncated, wall_s=round(time.monotonic() - start, 1),
                        **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in info.items()})


def main():
    env = OCDRacingEnv(setup=Setup())
    check_env(env, skip_render_check=True)
    print('check_env: passed')
    rng = np.random.default_rng(0)
    env.action_space.seed(0)
    print('random  :', json.dumps(episode(env, lambda o: env.action_space.sample(), 0)))
    policy = ScriptedPolicy(env)
    policy.reset()
    print('scripted:', json.dumps(episode(env, policy, 0)))


if __name__ == '__main__':
    main()
