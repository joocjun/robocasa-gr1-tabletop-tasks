from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)

# GR1 modality config (from pretrained GR00T-N1.6-3B model)
gr1_config = {
    "video": ModalityConfig(
        delta_indices=[0],
        modality_keys=["camera_ego_left"], # "camera_ego_left" is the key in the dataset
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
    ),
    "action": ModalityConfig(
        delta_indices=list(range(16)),  # action horizon of 16
        modality_keys=[
            "left_arm",
            "right_arm",
            "left_hand",
            "right_hand",
            "neck",
            "waist",
        ],
        action_configs=[
            # left_arm - relative
            ActionConfig(
                rep=ActionRepresentation.RELATIVE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
            # right_arm - relative
            ActionConfig(
                rep=ActionRepresentation.RELATIVE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
            # left_hand - relative
            ActionConfig(
                rep=ActionRepresentation.RELATIVE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
            # right_hand - relative
            ActionConfig(
                rep=ActionRepresentation.RELATIVE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
            # neck - relative
            ActionConfig(
                rep=ActionRepresentation.RELATIVE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
            # waist - absolute
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
        ],
    ),
    "language": ModalityConfig(
        delta_indices=[0],
        modality_keys=["task"],
    ),
}

# Register with GR1 embodiment tag
register_modality_config(gr1_config, embodiment_tag=EmbodimentTag.GR1_HUMAN)
