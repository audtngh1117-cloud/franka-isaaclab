# Copyright (c) 2022-2025, The Isaac Lab Project Developers
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Reward functions for the stacking task."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformer

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

##
# Reaching Rewards
##

def gripper_distance_to_cube(
    env: ManagerBasedRLEnv,
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    cube_cfg: SceneEntityCfg = SceneEntityCfg("cube_2"),
    beta: float = 10.0,
) -> torch.Tensor:
    """1 - tanh(beta * mean distance of [EEF, LF, RF])."""
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    cube: RigidObject = env.scene[cube_cfg.name]

    cube_pos = cube.data.root_pos_w            
    frames = ee_frame.data.target_pos_w        

    # 0=EEF, 1=left finger, 2=right finger
    eef = frames[:, 0, :]
    lf = frames[:, 1, :]
    rf = frames[:, 2, :]

    d_eef = torch.norm(cube_pos - eef, dim=1)
    d_lf  = torch.norm(cube_pos - lf,  dim=1)
    d_rf  = torch.norm(cube_pos - rf,  dim=1)
    d_mean = torch.stack([d_eef, d_lf, d_rf], dim=1).mean(dim=1)

    return 1.0 - torch.tanh(beta * d_mean)


##
# Lifting Rewards
##

def cube_lift_reward(
    env: ManagerBasedRLEnv,
    cube_cfg: SceneEntityCfg = SceneEntityCfg("cube_2"),
    target_clearance: float = 0.04,
    cube_size: float = 0.05,
) -> torch.Tensor:
    """Clearance-based lift in [0, 1]."""
    cube: RigidObject = env.scene[cube_cfg.name]

    cube_height = cube.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    clearance = cube_height - 0.5 * cube_size
    
    height_reward = torch.clamp(clearance / target_clearance, 0.0, 1.0)
    
    return height_reward


# Align Rewards

def cube_align_reward(
    env: 'ManagerBasedRLEnv',
    upper_cube_cfg: SceneEntityCfg = SceneEntityCfg("cube_2"),  
    lower_cube_cfg: SceneEntityCfg = SceneEntityCfg("cube_1"),  
    height_diff: float = 0.060,       
    beta: float = 10.0,            
    use_lift_gate: bool = True,       
    min_clearance: float = 0.02,      
    cube_size_upper: float = 0.05,    
) -> torch.Tensor:
    """(1 - tanh(beta * ||(p_u-p_l)-[0,0,h]||)) gated by lift."""
    upper: RigidObject = env.scene[upper_cube_cfg.name]
    lower: RigidObject = env.scene[lower_cube_cfg.name]

    pos_diff = upper.data.root_pos_w - lower.data.root_pos_w
    offset = torch.tensor([0.0, 0.0, height_diff], device=env.device)
    d_12 = torch.linalg.vector_norm(pos_diff - offset, dim=1)

    r_align = 1.0 - torch.tanh(beta * d_12)

    if use_lift_gate:
        origin_z = env.scene.env_origins[:, 2]
        center_z = upper.data.root_pos_w[:, 2]
        clearance = (center_z - origin_z) - 0.5 * cube_size_upper
        lifted = (clearance > min_clearance).to(r_align.dtype)
        r_align = r_align * lifted

    return torch.clamp(r_align, 0.0, 1.0)

##
# Stacking Rewards
##

def cube_stacking_reward(
    env: 'ManagerBasedRLEnv',
    upper_cube_cfg: SceneEntityCfg = SceneEntityCfg("cube_2"),
    lower_cube_cfg: SceneEntityCfg = SceneEntityCfg("cube_1"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    xy_threshold: float = 0.02,
    height_threshold: float = 0.02,
    height_diff: float = 0.060,
    gripper_far: float = 0.04,
    ee_pos_w: torch.Tensor | None = None,
    ee_index: int = 0,
    require_upper_above: bool = True,
) -> torch.Tensor:
    """I(xy_ok AND h_ok AND grip_ok [AND upper_above]) -> {0.0, 1.0}."""
    upper: RigidObject = env.scene[upper_cube_cfg.name]
    lower: RigidObject = env.scene[lower_cube_cfg.name]

    pos_diff = upper.data.root_pos_w - lower.data.root_pos_w
    device, dtype = pos_diff.device, pos_diff.dtype

    xy_ok = torch.linalg.vector_norm(pos_diff[:, :2], dim=1) < xy_threshold
    h_ok = torch.abs(pos_diff[:, 2] - height_diff) < height_threshold

    if ee_pos_w is None:
        ee: FrameTransformer = env.scene[ee_frame_cfg.name]
        if not hasattr(ee.data, "target_pos_w") or ee.data.target_pos_w is None:
            grip_ok = torch.ones_like(xy_ok, dtype=torch.bool, device=device)
        else:
            ee_pos_w = ee.data.target_pos_w[:, ee_index, :]
            ee_pos_w = ee_pos_w.to(device=device, dtype=dtype)
            grip_ok = torch.linalg.vector_norm(upper.data.root_pos_w - ee_pos_w, dim=1) > gripper_far
    else:
        ee_pos_w = ee_pos_w.to(device=device, dtype=dtype)
        grip_ok = torch.linalg.vector_norm(upper.data.root_pos_w - ee_pos_w, dim=1) > gripper_far

    stacked = torch.logical_and(xy_ok, torch.logical_and(h_ok, grip_ok))
    if require_upper_above:
        stacked = torch.logical_and(stacked, pos_diff[:, 2] > 0.0)
    return stacked.to(torch.float32)

##
# Action Rate Penalty
##

def action_rate_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    """-0.01 * ||a_t - a_{t-1}||^2."""
    # Store previous actions for next step
    if not hasattr(env, "_prev_actions"):
        env._prev_actions = env.action_manager.action.clone()
        return torch.zeros(env.num_envs, device=env.device)
    
    action_diff = torch.sum(torch.square(env.action_manager.action - env._prev_actions), dim=1)
    env._prev_actions = env.action_manager.action.clone()
    
    return -0.01 * action_diff
