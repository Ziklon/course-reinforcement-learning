
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import math

# ————————————
# Helpers para Gym v0/v1
# ————————————
def reset_env(env, seed=None):
    out = env.reset(seed=seed)
    return out[0] if isinstance(out, tuple) else out

def step_env(env, action):
    out = env.step(action)
    if len(out) == 5:  # API v1: obs, reward, terminated, truncated, info
        obs, r, term, trunc, info = out
        done = term or trunc
    else:              # API v0: obs, reward, done, info
        obs, r, done, info = out
    return obs, r, done, info