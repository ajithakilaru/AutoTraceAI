"""Installation smoke test for HighwayEnv and Gymnasium.

This is the only place where randomly sampled actions are used: it checks that the
installed packages work together, not how AutoTrace drives.
"""

import gymnasium as gym
import highway_env  # noqa: F401  (registers the HighwayEnv environments)


def test_stock_highway_env_runs_with_random_actions() -> None:
    env = gym.make("highway-v0")
    try:
        env.reset(seed=0)
        env.action_space.seed(0)
        for _ in range(3):
            _, _, terminated, truncated, info = env.step(env.action_space.sample())
            assert "crashed" in info
            if terminated or truncated:
                break
    finally:
        env.close()
