##NOTE(SJ): Unified ALLEX modality config — consolidates all ALLEX configs into one
## so ALL ALLEX data sources (sim teleop, real teleop, human retargeting, etc.)
## share the same embodiment tag (ALLEX_HUMAN, slot 6) and thus the same action head
## projector weights. This enables cross-dataset transfer.
##
## Previously:
##   - allex_egostereo_ck40_config_absolute.py → NEW_EMBODIMENT (slot 10), stereo, absolute
##   - allex_egostereo_ck40_config.py          → NEW_EMBODIMENT (slot 10), stereo, relative
##   - human_allex.py                          → ALLEX_HUMAN (slot 6), mono, absolute
##   - human_allex_relative_config.py          → ALLEX_HUMAN (slot 6), mono, relative
##
## This unified config uses:
##   - Camera: stereo (camera_ego_left + camera_ego_right)
##     Mono datasets (egodex/vitra human retargeting) only have camera_ego_left.
##     The processor gracefully skips missing camera views — the VLM handles
##     variable image counts naturally (1 image vs 2 images = different token counts).
##   - All 6 joint groups with *_joints naming
##   - Action: absolute, horizon=40
##   - No sin_cos_embedding (matches original ALLEX configs)
##   - Language key: "annotation.human.task_description"
##   - expected_dims: provided so processor can zero-pad if a dataset ever lacks a joint group

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)

##NOTE(SJ): Joint dims from ALLEX modality.json:
##   right_arm_joints: 7, left_arm_joints: 7, right_hand_joints: 15,
##   left_hand_joints: 15, neck_joints: 2, waist_joints: 2
## Total = 48 dims
ALLEX_JOINT_DIMS = {
    "right_arm_joints": 7,
    "left_arm_joints": 7,
    "right_hand_joints": 15,
    "left_hand_joints": 15,
    "neck_joints": 2,
    "waist_joints": 2,
}

unified_allex_config = {
    "video": ModalityConfig(
        delta_indices=[0],
        modality_keys=[
            "camera_ego_left",
            "camera_ego_right",
        ],
    ),
    "state": ModalityConfig(
        delta_indices=[0],
        modality_keys=[
            "right_arm_joints",
            "left_arm_joints",
            "right_hand_joints",
            "left_hand_joints",
            "neck_joints",
            "waist_joints",
        ],
        expected_dims=ALLEX_JOINT_DIMS,
    ),
    "action": ModalityConfig(
        delta_indices=list(range(40)),
        modality_keys=[
            "right_arm_joints",
            "left_arm_joints",
            "right_hand_joints",
            "left_hand_joints",
            "neck_joints",
            "waist_joints",
        ],
        action_configs=[
            ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),  # right_arm_joints
            ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),  # left_arm_joints
            ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),  # right_hand_joints
            ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),  # left_hand_joints
            ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),  # neck_joints
            ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),  # waist_joints
        ],
        expected_dims=ALLEX_JOINT_DIMS,
    ),
    "language": ModalityConfig(
        delta_indices=[0],
        modality_keys=["annotation.human.task_description"],
    ),
}

register_modality_config(unified_allex_config, embodiment_tag=EmbodimentTag.ALLEX_HUMAN)
