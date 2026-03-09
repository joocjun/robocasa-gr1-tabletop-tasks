##NOTE(SJ): Unified GR1 modality config — consolidates gr1_config.py and gr1_tabletop_config.py
## into a single config so ALL GR1 data sources (sim teleop, human retargeting, etc.)
## share the same embodiment tag (GR1, slot 20) and thus the same action head projector weights.
##
## Previously:
##   - gr1_config.py        → GR1_HUMAN tag (slot 5), 6 joints, camera_ego_left
##   - gr1_tabletop_config.py → GR1/NEW_EMBODIMENT tag (slot 20/10), 5 joints (no neck), ego_view
##
## This unified config uses:
##   - Camera: ego_view (mono) — matches GR1 tabletop benchmark requirement
##     Egodex/Vitra GR1 datasets were renamed on disk: camera_ego_left → ego_view
##   - All 6 upper-body joint groups including neck — tabletop data has neck in the dataset,
##     the old config just wasn't using it
##   - Action: relative (waist=absolute) — matches original GR1 pretrained behavior
##   - Action horizon: 16
##   - sin_cos_embedding: yes
##   - Language key: "task"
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

##NOTE(SJ): Joint dims from GR1 modality.json:
##   left_arm: 7, left_hand: 6, neck: 3, right_arm: 7, right_hand: 6, waist: 3
## Total upper-body = 32 dims (excludes left_leg: 6, right_leg: 6)
GR1_JOINT_DIMS = {
    "left_arm": 7,
    "right_arm": 7,
    "left_hand": 6,
    "right_hand": 6,
    "neck": 3,
    "waist": 3,
}

unified_gr1_config = {
    "video": ModalityConfig(
        delta_indices=[0],
        modality_keys=["ego_view"],
    ),
    "state": ModalityConfig(
        delta_indices=[0],
        modality_keys=[
            "left_arm",
            "right_arm",
            "left_hand",
            "right_hand",
            "neck",
            "waist",
        ],
        sin_cos_embedding_keys=[
            "left_arm",
            "right_arm",
            "left_hand",
            "right_hand",
            "neck",
            "waist",
        ],
        expected_dims=GR1_JOINT_DIMS,
    ),
    "action": ModalityConfig(
        delta_indices=list(range(16)),
        modality_keys=[
            "left_arm",
            "right_arm",
            "left_hand",
            "right_hand",
            "neck",
            "waist",
        ],
        action_configs=[
            ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),  # left_arm
            ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),  # right_arm
            ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),  # left_hand
            ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),  # right_hand
            ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),  # neck
            ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),  # waist
        ],
        expected_dims=GR1_JOINT_DIMS,
    ),
    "language": ModalityConfig(
        delta_indices=[0],
        modality_keys=["task"],
    ),
}

register_modality_config(unified_gr1_config, embodiment_tag=EmbodimentTag.GR1)
