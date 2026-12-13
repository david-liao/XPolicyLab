"""Perception ablation of GPT_6_Astra_Direct_EEF; the mode is set by this policy's eval.sh."""

from XPolicyLab.policy.GPT_6_Astra_Direct_EEF.deploy import (
    eval_one_episode,
    eval_one_episode_batch,
)

__all__ = ["eval_one_episode", "eval_one_episode_batch"]
