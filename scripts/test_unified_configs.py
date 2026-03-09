#!/usr/bin/env python3
"""Smoke test for unified embodiment configs.

Tests the specific code changes:
1. Config registration + expected_dims validation
2. Missing camera view handling in _get_vlm_inputs
3. Missing joint group zero-padding + action_mask in action concatenation
4. Missing state key zero-padding in state concatenation
"""
import os
import sys
import numpy as np
from PIL import Image
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.unified_gr1_config import unified_gr1_config, GR1_JOINT_DIMS
from configs.unified_allex_config import unified_allex_config, ALLEX_JOINT_DIMS


def test_config_registration():
    """Test 1: Configs load and register with expected_dims."""
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS

    assert 'gr1' in MODALITY_CONFIGS
    assert 'allex_human' in MODALITY_CONFIGS

    gr1 = MODALITY_CONFIGS['gr1']
    assert gr1['video'].modality_keys == ['ego_view']
    assert len(gr1['action'].modality_keys) == 6
    assert gr1['state'].expected_dims == GR1_JOINT_DIMS
    assert gr1['action'].expected_dims == GR1_JOINT_DIMS

    allex = MODALITY_CONFIGS['allex_human']
    assert allex['video'].modality_keys == ['camera_ego_left', 'camera_ego_right']
    assert len(allex['action'].modality_keys) == 6
    assert allex['state'].expected_dims == ALLEX_JOINT_DIMS

    # Test expected_dims validation: missing key should fail
    from gr00t.data.types import ModalityConfig
    try:
        bad = ModalityConfig(
            delta_indices=[0],
            modality_keys=["a", "b"],
            expected_dims={"a": 3},  # missing "b"
        )
        assert False, "Should have raised AssertionError"
    except AssertionError as e:
        assert "expected_dims missing entry for modality_key 'b'" in str(e)

    print("Test 1 PASSED: Config registration + expected_dims validation")


def test_missing_camera_view():
    """Test 2: _get_vlm_inputs skips missing views gracefully."""
    from gr00t.model.gr00t_n1d6.processing_gr00t_n1d6 import Gr00tN1d6Processor

    processor = Gr00tN1d6Processor.from_pretrained("nvidia/GR00T-N1.6-3B")

    fake_img = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))

    # Stereo config but only left camera available
    result = processor._get_vlm_inputs(
        image_keys=["camera_ego_left", "camera_ego_right"],
        images={"camera_ego_left": [fake_img]},  # only left
        image_transform=processor.eval_image_transform,
        language="pick up the cup",
    )
    assert "vlm_content" in result
    assert len(result["vlm_content"]["images"]) == 1  # only 1 image passed
    print("Test 2 PASSED: Missing camera view skipped (1 of 2 views)")

    # All views missing should fail
    try:
        processor._get_vlm_inputs(
            image_keys=["camera_ego_left", "camera_ego_right"],
            images={"some_other_camera": [fake_img]},
            image_transform=processor.eval_image_transform,
            language="test",
        )
        assert False, "Should have raised AssertionError"
    except AssertionError as e:
        assert "No matching image keys found" in str(e)
    print("  Also verified: all views missing raises error")


def test_missing_joint_group_action():
    """Test 3: Action concatenation with missing joint group."""
    # Simulate what the processor does in lines 309-369
    action_config = unified_gr1_config["action"]
    action_keys = action_config.modality_keys  # [left_arm, right_arm, left_hand, right_hand, neck, waist]
    # GR1 upper-body = 32 dims, model max is larger (e.g. 64)
    max_action_dim = 64

    # Provide all keys EXCEPT neck
    normalized_actions = {
        "left_arm": np.random.randn(16, 7).astype(np.float32),
        "right_arm": np.random.randn(16, 7).astype(np.float32),
        "left_hand": np.random.randn(16, 6).astype(np.float32),
        "right_hand": np.random.randn(16, 6).astype(np.float32),
        # "neck" is MISSING
        "waist": np.random.randn(16, 3).astype(np.float32),
    }

    # Replicate processor logic
    action_parts = []
    per_key_mask = []
    for key in action_keys:
        if key in normalized_actions:
            part = torch.from_numpy(normalized_actions[key])
            action_parts.append(part)
            per_key_mask.append(torch.ones(part.shape[-1]))
        else:
            assert action_config.expected_dims is not None
            dim = action_config.expected_dims[key]
            t = action_parts[0].shape[0] if action_parts else 1
            action_parts.append(torch.zeros(t, dim))
            per_key_mask.append(torch.zeros(dim))

    actions = torch.cat(action_parts, dim=-1)
    per_key_mask = torch.cat(per_key_mask)
    action_dim = actions.shape[1]  # 7+7+6+6+3+3 = 32

    assert action_dim == 32, f"Expected 32, got {action_dim}"
    assert actions.shape == (16, 32), f"Expected (16, 32), got {actions.shape}"

    # Verify neck dims are zero
    # left_arm(7) + right_arm(7) + left_hand(6) + right_hand(6) = 26
    # neck starts at 26, width 3
    neck_slice = actions[:, 26:29]
    assert torch.all(neck_slice == 0), "Neck dims should be all zeros"

    # Verify neck mask is 0
    assert torch.all(per_key_mask[26:29] == 0), "Neck mask should be 0"

    # Verify waist is NOT zero (real data)
    waist_slice = actions[:, 29:32]
    assert not torch.all(waist_slice == 0), "Waist should have real data"
    assert torch.all(per_key_mask[29:32] == 1), "Waist mask should be 1"

    # Pad to max dims and create full mask
    padded_actions = torch.cat([actions, torch.zeros(16, max_action_dim - 32)], dim=-1)
    action_mask = torch.ones_like(padded_actions)
    action_mask[:, action_dim:] = 0
    full_key_mask = torch.cat([per_key_mask, torch.zeros(max_action_dim - action_dim)])
    action_mask *= full_key_mask.unsqueeze(0)

    # Verify final mask
    assert action_mask.shape == (16, max_action_dim), f"Expected (16, {max_action_dim}), got {action_mask.shape}"
    assert torch.all(action_mask[:, 26:29] == 0), "Neck in final mask should be 0"
    assert torch.all(action_mask[:, :26] == 1), "First 26 dims should be 1"
    assert torch.all(action_mask[:, 29:32] == 1), "Waist in final mask should be 1"
    assert torch.all(action_mask[:, 32:] == 0), "Padding beyond 32 should be 0"

    print("Test 3 PASSED: Missing neck zero-padded, mask correct")


def test_missing_joint_group_state():
    """Test 4: State concatenation with missing joint group."""
    state_config = unified_gr1_config["state"]
    state_keys = state_config.modality_keys

    # Provide all keys EXCEPT neck
    normalized_states = {
        "left_arm": np.random.randn(1, 7).astype(np.float32),
        "right_arm": np.random.randn(1, 7).astype(np.float32),
        "left_hand": np.random.randn(1, 6).astype(np.float32),
        "right_hand": np.random.randn(1, 6).astype(np.float32),
        # "neck" is MISSING
        "waist": np.random.randn(1, 3).astype(np.float32),
    }

    state_parts = []
    for key in state_keys:
        if key in normalized_states:
            state_parts.append(torch.from_numpy(normalized_states[key]))
        else:
            assert state_config.expected_dims is not None
            dim = state_config.expected_dims[key]
            t = state_parts[0].shape[0] if state_parts else 1
            state_parts.append(torch.zeros(t, dim))

    states = torch.cat(state_parts, dim=-1)
    assert states.shape == (1, 32), f"Expected (1, 32), got {states.shape}"

    # Verify neck dims are zero
    neck_slice = states[:, 26:29]
    assert torch.all(neck_slice == 0), "Neck state dims should be all zeros"

    # Verify waist has real data
    waist_slice = states[:, 29:32]
    assert not torch.all(waist_slice == 0), "Waist should have real data"

    print("Test 4 PASSED: Missing neck state zero-padded correctly")


if __name__ == "__main__":
    test_config_registration()
    test_missing_camera_view()
    test_missing_joint_group_action()
    test_missing_joint_group_state()
    print("\nAll tests PASSED!")
