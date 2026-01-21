# GR00T N1.6 Data & Inference Pipeline 상세 분석

이 문서는 GR00T N1.6에서 relative action이 어떻게 계산되는지, N1.5 대비 data/inference pipeline이 어떻게 달라졌는지 상세히 분석합니다.

## 목차

1. [핵심 데이터 타입](#1-핵심-데이터-타입)
2. [Relative Action 계산 상세 분석](#2-relative-action-계산-상세-분석)
3. [StateActionProcessor 상세 분석](#3-stateactionprocessor-상세-분석)
4. [Inference Pipeline 상세 분석](#4-inference-pipeline-상세-분석)
5. [Training Pipeline 상세 분석](#5-training-pipeline-상세-분석)
6. [N1.5 vs N1.6 비교](#6-n15-vs-n16-비교)
7. [ActionChunk와 Pose 클래스](#7-actionchunk와-pose-클래스)
8. [Configuration 상세](#8-configuration-상세)

---

## 1. 핵심 데이터 타입

### 1.1 ActionConfig (gr00t/data/types.py:61-65)

```python
@dataclass
class ActionConfig:
    rep: ActionRepresentation      # RELATIVE, DELTA, or ABSOLUTE
    type: ActionType               # EEF or NON_EEF
    format: ActionFormat           # DEFAULT, XYZ_ROT6D, XYZ_ROTVEC
    state_key: str | None = None   # 매핑할 state key (None이면 action key와 동일)
```

**ActionRepresentation 종류**:
```python
class ActionRepresentation(Enum):
    RELATIVE = "relative"   # 현재 상태 기준 상대값
    DELTA = "delta"         # 이전 action 기준 변화량
    ABSOLUTE = "absolute"   # 절대 좌표
```

**ActionType 종류**:
```python
class ActionType(Enum):
    EEF = "eef"           # End-effector (SE(3) 변환 사용)
    NON_EEF = "non_eef"   # Joint space (단순 덧셈/뺄셈)
```

### 1.2 ModalityConfig (gr00t/data/types.py:68-102)

```python
@dataclass
class ModalityConfig:
    delta_indices: list[int]           # 샘플링할 relative index
    modality_keys: list[str]           # 로드할 데이터 키
    sin_cos_embedding_keys: list[str] | None = None   # sin/cos 인코딩 적용 키
    mean_std_embedding_keys: list[str] | None = None  # mean/std 정규화 적용 키
    action_configs: list[ActionConfig] | None = None  # action별 설정
```

### 1.3 VLAStepData (gr00t/data/types.py:36-57)

```python
@dataclass
class VLAStepData:
    images: dict[str, list[np.ndarray]]   # view_name -> [np.ndarray, ...]
    states: dict[str, np.ndarray]         # state_name -> (T, D) or (D,)
    actions: dict[str, np.ndarray]        # action_name -> (horizon, D)
    text: str | None = None               # task instruction
    embodiment: EmbodimentTag = EmbodimentTag.NEW_EMBODIMENT
    is_demonstration: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
```

---

## 2. Relative Action 계산 상세 분석

### 2.1 Action Key ↔ State Key 매핑 규칙

`ActionConfig.state_key` 필드가 매핑을 결정합니다:

| state_key 값 | 동작 |
|--------------|------|
| `None` (기본값) | action key와 동일한 이름의 state key 사용 |
| 문자열 지정 | 지정된 state key 사용 |

**코드 위치**: `gr00t/data/state_action/state_action_processor.py:337-338`
```python
# Determine which state key to use as reference
state_key = action_config.state_key if action_config.state_key else key
```

### 2.2 Training 시 Relative 변환 (apply_action)

**파일**: `gr00t/data/state_action/state_action_processor.py:294-380`

```python
def apply_action(
    self,
    action: dict[str, np.ndarray],
    embodiment_tag: str,
    state: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """
    Apply action processing (absolute->relative conversion, normalization).

    Processing order:
    1. Convert absolute actions to relative (if configured)
    2. Normalize actions
    """
    action = deepcopy(action)  # 입력 수정 방지

    # Step 1: Absolute → Relative 변환
    modality_keys = self.modality_configs[embodiment_tag]["action"].modality_keys
    action_configs = self.modality_configs[embodiment_tag]["action"].action_configs

    if action_configs is not None:
        for key, action_config in zip(modality_keys, action_configs):
            if action_config.rep == ActionRepresentation.RELATIVE and self.use_relative_action:
                # state_key 결정
                state_key = action_config.state_key if action_config.state_key else key

                # 마지막 state를 reference로 사용
                reference_state = state[state_key][-1]  # shape: (D,)

                # absolute → relative 변환
                action[key] = self._convert_to_relative_action(
                    action=action[key],           # shape: (T, D)
                    reference_state=reference_state,
                    action_type=action_config.type,
                    action_format=action_config.format,
                )

    # Step 2: 정규화
    normalized_values = {}
    for joint_group in modality_keys:
        params = self.norm_params[embodiment_tag]["action"][joint_group]

        # mean_std 또는 min_max 정규화 선택
        if joint_group in mean_std_embedding_keys:
            normalized = normalize_values_meanstd(action[joint_group], params)
        else:
            normalized = normalize_values_minmax(action[joint_group], params)

        if self.clip_outliers:
            normalized = np.clip(normalized, -1.0, 1.0)

        normalized_values[joint_group] = normalized

    return normalized_values
```

### 2.3 Inference 시 Absolute 변환 (unapply_action)

**파일**: `gr00t/data/state_action/state_action_processor.py:382-487`

```python
def unapply_action(
    self,
    action: dict[str, np.ndarray],
    embodiment_tag: str,
    state: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """
    Reverse action processing (denormalization, relative->absolute conversion).

    Processing order:
    1. Denormalize actions
    2. Convert relative actions to absolute (if configured)
    """
    # Step 1: 역정규화
    unnormalized_values = {}
    modality_keys = self.modality_configs[embodiment_tag]["action"].modality_keys

    for joint_group in modality_keys:
        params = self.norm_params[embodiment_tag]["action"][joint_group]

        if joint_group in mean_std_embedding_keys:
            unnormalized = unnormalize_values_meanstd(action[joint_group], params)
        else:
            unnormalized = unnormalize_values_minmax(action[joint_group], params)

        unnormalized_values[joint_group] = unnormalized

    # Step 2: Relative → Absolute 변환
    action_configs = self.modality_configs[embodiment_tag]["action"].action_configs

    if action_configs is not None:
        for key, action_config in zip(modality_keys, action_configs):
            if action_config.rep == ActionRepresentation.RELATIVE and self.use_relative_action:
                state_key = action_config.state_key if action_config.state_key else key
                relative_action = unnormalized_values[key]

                # 배치 처리
                is_batched = relative_action.ndim == 3
                if not is_batched:
                    relative_action = relative_action[None, :]  # (1, T, D)
                    reference_state = state[state_key][None, :]
                else:
                    reference_state = state[state_key]

                # 배치별로 absolute 변환
                absolute_actions = []
                for s, a in zip(reference_state, relative_action):
                    # 마지막 timestep의 state를 reference로 사용
                    absolute_action = self._convert_to_absolute_action(
                        action=a,                    # (T, D)
                        reference_state=s[-1],       # (D,)
                        action_type=action_config.type,
                        action_format=action_config.format,
                    )
                    absolute_actions.append(absolute_action)

                if is_batched:
                    unnormalized_values[key] = np.stack(absolute_actions, axis=0)
                else:
                    unnormalized_values[key] = absolute_actions[0]

    return unnormalized_values
```

### 2.4 NON_EEF (Joint Space) 변환

**Relative 변환** (`_convert_to_relative_action`):
```python
# gr00t/data/state_action/state_action_processor.py:628-630
action_chunking = JointActionChunk([JointPose(m) for m in action])
reference_frame = JointPose(reference_state)
relative_action_chunking = action_chunking.relative_chunking(reference_frame=reference_frame)
```

**JointActionChunk.relative_chunking** (action_chunking.py:67-94):
```python
def relative_chunking(self, reference_frame: PoseType | None = None) -> "ActionChunk[PoseType]":
    ref_pose = reference_frame if reference_frame is not None else self._poses[0]
    # 각 pose에서 reference를 뺌
    relative_poses: List[PoseType] = [pose - ref_pose for pose in self._poses]
    return self.__class__(relative_poses, times=self.times)
```

**JointPose 뺄셈** (pose.py:239-259):
```python
def _compute_relative(self, other):
    # 단순 뺄셈
    relative_joints = self.joints - other.joints
    return JointPose(joints=relative_joints, joint_names=self.joint_names)
```

**Absolute 변환** (`_convert_to_absolute_action`):
```python
# gr00t/data/state_action/state_action_processor.py:671-678
rel_action = JointActionChunk([JointPose(pose) for pose in action])
reference_frame = JointPose(reference_state)
abs_action = rel_action.to_absolute_chunking(reference_frame=reference_frame)
```

**JointActionChunk.to_absolute_chunking** (action_chunking.py:336-371):
```python
def to_absolute_chunking(self, reference_frame: JointPose) -> "JointActionChunk":
    absolute_poses: List[JointPose] = []
    for relative_pose in self._poses:
        # reference + relative = absolute
        absolute_joints = reference_frame.joints + relative_pose.joints
        absolute_pose = JointPose(joints=absolute_joints, joint_names=reference_frame.joint_names)
        absolute_poses.append(absolute_pose)
    return JointActionChunk(absolute_poses, times=self.times)
```

### 2.5 EEF (End-Effector) 변환

**Relative 변환**:
```python
# gr00t/data/state_action/state_action_processor.py:611-626
action_chunking = EndEffectorActionChunk([
    EndEffectorPose(translation=m[:3], rotation=m[3:], rotation_type="rot6d")
    for m in action
])
reference_frame = EndEffectorPose(
    translation=reference_state[:3],
    rotation=reference_state[3:],
    rotation_type="rot6d",
)
relative_action_chunking = action_chunking.relative_chunking(reference_frame=reference_frame)
```

**EndEffectorPose 뺄셈** (pose.py:636-657):
```python
def _compute_relative(self, other):
    """
    T_relative = T_other^{-1} @ T_self
    """
    T_self = self.homogeneous
    T_other = other.homogeneous
    T_relative = relative_transformation(T_other, T_self)
    return EndEffectorPose(homogeneous=T_relative)
```

**relative_transformation** (pose.py:40-55):
```python
def relative_transformation(T0, Tt):
    """T_relative = T0^{-1} @ Tt"""
    T_relative = invert_transformation(T0) @ Tt
    return T_relative
```

**Absolute 변환** (action_chunking.py:586-620):
```python
def to_absolute_chunking(self, reference_frame: EndEffectorPose) -> "EndEffectorActionChunk":
    T_ref = reference_frame.homogeneous
    absolute_poses: List[EndEffectorPose] = []
    for relative_pose in self._poses:
        T_relative = relative_pose.homogeneous
        # T_absolute = T_ref @ T_relative
        T_absolute = T_ref @ T_relative
        absolute_pose = EndEffectorPose(homogeneous=T_absolute)
        absolute_poses.append(absolute_pose)
    return EndEffectorActionChunk(absolute_poses, times=self.times)
```

---

## 3. StateActionProcessor 상세 분석

### 3.1 초기화

**파일**: `gr00t/data/state_action/state_action_processor.py:44-85`

```python
class StateActionProcessor:
    def __init__(
        self,
        modality_configs: dict[str, dict[str, ModalityConfig]],
        statistics: dict[str, dict[str, dict[str, dict[str, list[float]]]]] | None = None,
        use_percentiles: bool = False,        # q01/q99 vs min/max
        clip_outliers: bool = True,           # [-1, 1] 클리핑
        apply_sincos_state_encoding: bool = False,
        use_relative_action: bool = False,    # relative action 활성화
    ):
```

### 3.2 Statistics 구조

```python
statistics = {
    "embodiment_tag": {
        "state": {
            "joint_group_name": {
                "min": [...],
                "max": [...],
                "mean": [...],
                "std": [...],
                "q01": [...],
                "q99": [...]
            }
        },
        "action": { ... },
        "relative_action": {  # RELATIVE action 사용 시 필요
            "joint_group_name": {
                "min": [...],
                "max": [...],
                ...
            }
        }
    }
}
```

### 3.3 정규화 파라미터 계산

**파일**: `gr00t/data/state_action/state_action_processor.py:112-171`

```python
def _compute_normalization_parameters(self) -> None:
    for embodiment_tag in self.statistics:
        for modality in ["state", "action"]:
            for joint_group, stats in self.statistics[embodiment_tag][modality].items():
                # percentile 또는 min/max 선택
                if self.use_percentiles:
                    min_vals = np.array(stats["q01"])
                    max_vals = np.array(stats["q99"])
                else:
                    min_vals = np.array(stats["min"])
                    max_vals = np.array(stats["max"])

                self.norm_params[embodiment_tag][modality][joint_group] = {
                    "min": min_vals,
                    "max": max_vals,
                    "mean": np.array(stats["mean"]),
                    "std": np.array(stats["std"]),
                    "dim": range_vals.shape[0],
                }

        # RELATIVE action의 경우 relative_action statistics로 덮어쓰기
        if "action" in self.modality_configs[embodiment_tag]:
            for key, action_config in zip(modality_keys, action_configs):
                if action_config.rep == ActionRepresentation.RELATIVE and self.use_relative_action:
                    # relative_action statistics 사용
                    self.norm_params[embodiment_tag]["action"][key] = \
                        self.statistics[embodiment_tag]["relative_action"][key]
```

### 3.4 정규화 전략

| 전략 | 수식 | 사용 조건 |
|------|------|-----------|
| Min-Max | `(x - min) / (max - min) * 2 - 1` → [-1, 1] | 기본값 |
| Mean-Std | `(x - mean) / std` | `mean_std_embedding_keys`에 포함 |
| Sin-Cos | `[sin(x), cos(x)]` | `sin_cos_embedding_keys`에 포함 (차원 2배) |

---

## 4. Inference Pipeline 상세 분석

### 4.1 전체 흐름

```
┌─────────────────────────────────────────────────────────────────────────────┐
│  1. Gr00tPolicy.get_action(observation)                                      │
│     gr00t/policy/gr00t_policy.py:306-358                                    │
└─────────────────────────────────────────────────────────────────────────────┘
                                    ↓
┌─────────────────────────────────────────────────────────────────────────────┐
│  2. Unbatch & Convert to VLAStepData                                         │
│     - _unbatch_observation(): 배치 분리                                      │
│     - _to_vla_step_data(): VLAStepData 변환                                 │
└─────────────────────────────────────────────────────────────────────────────┘
                                    ↓
┌─────────────────────────────────────────────────────────────────────────────┐
│  3. Processor Forward (Gr00tN1d6Processor.__call__)                         │
│     gr00t/model/gr00t_n1d6/processing_gr00t_n1d6.py:287-388                 │
│     a) state_action_processor.apply(state, action, embodiment_tag)          │
│        - State 정규화                                                        │
│        - Action absolute → relative 변환 (training only)                    │
│        - Action 정규화                                                       │
│     b) Image transform (crop, resize, augmentation)                         │
│     c) VLM processing (tokenization)                                        │
└─────────────────────────────────────────────────────────────────────────────┘
                                    ↓
┌─────────────────────────────────────────────────────────────────────────────┐
│  4. Collation (Gr00tN1d6DataCollator.__call__)                              │
│     gr00t/model/gr00t_n1d6/processing_gr00t_n1d6.py:69-101                  │
│     - 배치 생성                                                              │
│     - VLM input 처리                                                         │
└─────────────────────────────────────────────────────────────────────────────┘
                                    ↓
┌─────────────────────────────────────────────────────────────────────────────┐
│  5. Model Inference                                                          │
│     model.get_action(**collated_inputs)                                     │
│     → normalized_action: (B, T_action, D_action)                            │
│       [-1, 1] 범위의 정규화된 RELATIVE action                               │
└─────────────────────────────────────────────────────────────────────────────┘
                                    ↓
┌─────────────────────────────────────────────────────────────────────────────┐
│  6. Action Decoding (processor.decode_action)                                │
│     gr00t/model/gr00t_n1d6/processing_gr00t_n1d6.py:228-250                 │
│     a) Split: 연결된 action을 joint group별로 분리                           │
│     b) state_action_processor.unapply_action()                              │
│        - 역정규화 (denormalize)                                              │
│        - Relative → Absolute 변환                                           │
└─────────────────────────────────────────────────────────────────────────────┘
                                    ↓
┌─────────────────────────────────────────────────────────────────────────────┐
│  7. Output                                                                   │
│     Dict: {"joint_key": np.ndarray[float32, (B, T_action, D)], ...}         │
│     → 로봇 컨트롤러로 전송 가능한 절대 action                               │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 4.2 Gr00tPolicy._get_action 상세

**파일**: `gr00t/policy/gr00t_policy.py:306-358`

```python
def _get_action(
    self, observation: dict[str, Any], options: dict[str, Any] | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    # Step 1: 배치 분리
    unbatched_observations = self._unbatch_observation(observation)
    processed_inputs = []

    # Step 2: 각 observation 처리
    states = []
    for obs in unbatched_observations:
        vla_step_data = self._to_vla_step_data(obs)
        states.append(vla_step_data.states)  # dict[str, np.ndarray]
        messages = [{"type": MessageType.EPISODE_STEP.value, "content": vla_step_data}]
        processed_inputs.append(self.processor(messages))

    # Step 3: Collation
    collated_inputs = self.collate_fn(processed_inputs)
    collated_inputs = _rec_to_dtype(collated_inputs, dtype=torch.bfloat16)

    # Step 4: Model inference
    with torch.inference_mode():
        model_pred = self.model.get_action(**collated_inputs)
    normalized_action = model_pred["action_pred"].float()

    # Step 5: Action decoding (unnormalize + relative→absolute)
    batched_states = {}
    for k in self.modality_configs["state"].modality_keys:
        batched_states[k] = np.stack([s[k] for s in states], axis=0)  # (B, T, D)

    unnormalized_action = self.processor.decode_action(
        normalized_action.cpu().numpy(), self.embodiment_tag, batched_states
    )

    # Step 6: Cast to float32
    casted_action = {
        key: value.astype(np.float32) for key, value in unnormalized_action.items()
    }
    return casted_action, {}
```

### 4.3 Gr00tN1d6Processor.decode_action 상세

**파일**: `gr00t/model/gr00t_n1d6/processing_gr00t_n1d6.py:228-250`

```python
def decode_action(
    self,
    action: np.ndarray,  # (B, T, D_total) or (T, D_total)
    embodiment_tag: EmbodimentTag,
    state: dict[str, np.ndarray] | None = None,
):
    """Undo action normalization and convert relative actions to absolute."""
    # Step 1: 연결된 action을 joint group별로 분리
    out_dict = {}
    start_idx = 0
    joint_groups = self.modality_configs[embodiment_tag.value]["action"].modality_keys
    action_horizon = len(self.modality_configs[embodiment_tag.value]["action"].delta_indices)

    for key in joint_groups:
        joint_dim = self.state_action_processor.norm_params[embodiment_tag.value]["action"][key]["dim"].item()
        out_dict[key] = action[..., :action_horizon, start_idx : start_idx + joint_dim]
        start_idx += joint_dim

    # Step 2: StateActionProcessor로 역정규화 + absolute 변환
    return self.state_action_processor.unapply_action(
        out_dict, embodiment_tag.value, state=state
    )
```

---

## 5. Training Pipeline 상세 분석

### 5.1 ShardedSingleStepDataset

**파일**: `gr00t/data/dataset/sharded_single_step_dataset.py`

```python
class ShardedSingleStepDataset(ShardedDataset):
    """Step-level 데이터셋 (N1.5의 episode-level 대비)"""

    def __init__(
        self,
        dataset_path: str | Path,
        embodiment_tag: EmbodimentTag,
        modality_configs: dict[str, ModalityConfig],
        video_backend: str = "torchcodec",      # N1.6: configurable backend
        shard_size: int = 2**10,                # 1024 steps per shard
        episode_sampling_rate: float = 0.1,     # 10% 샘플링
        seed: int = 42,
    ):
        self.episode_loader = LeRobotEpisodeLoader(...)
        self.shard_dataset()  # Balanced sharding
```

### 5.2 Sharding 전략

```python
def shard_dataset(self):
    """
    Balanced sharding:
    1. Episode 순서 셔플
    2. 각 episode를 여러 sub-sequence로 분할
    3. Greedy하게 shard에 할당 (가장 작은 shard에 추가)
    """
    shuffled_episode_indices = self.rng.permutation(len(self.episode_loader.episode_lengths))
    num_splits = int(1 / self.episode_sampling_rate)  # e.g., 10 for 0.1

    for ep_idx in shuffled_episode_indices:
        step_indices = np.arange(0, self.get_effective_episode_length(ep_idx))
        self.rng.shuffle(step_indices)

        for i in range(num_splits):
            split_step_indices = step_indices[i::num_splits]
            # Greedy: 가장 작은 shard에 할당
            shard_index = np.argmin(shard_lengths)
            sharded_episodes[shard_index].append((ep_idx, split_step_indices))
            shard_lengths[shard_index] += len(split_step_indices)
```

### 5.3 Datapoint 추출

```python
def get_datapoint(self, episode_data: pd.DataFrame, step_index: int) -> dict:
    vla_step_data = extract_step_data(
        episode_data, step_index, self.modality_configs, self.embodiment_tag
    )
    messages = [{"type": MessageType.EPISODE_STEP.value, "content": vla_step_data}]
    return self.processor(messages)  # Gr00tN1d6Processor.__call__
```

### 5.4 extract_step_data

**파일**: `gr00t/data/dataset/sharded_single_step_dataset.py:13-63`

```python
def extract_step_data(
    episode_data: pd.DataFrame,
    step_index: int,
    modality_configs: dict[str, ModalityConfig],
    embodiment_tag: EmbodimentTag,
) -> VLAStepData:
    step_data = {}

    for modality, config in modality_configs.items():
        step_data[modality] = {}
        # delta_indices에 따라 timestep 샘플링
        indices_to_load = [step_index + delta_index for delta_index in config.delta_indices]

        for key in config.modality_keys:
            modality_data = episode_data[f"{modality}.{key}"].iloc[indices_to_load]

            if modality in ["state", "action"]:
                # state/action: (T, D) array로 스택
                step_data[modality][key] = np.vstack([...])
            else:
                # video/language: list로 유지
                step_data[modality][key] = modality_data.tolist()

    return VLAStepData(
        images=step_data.get("video", {}),
        states=step_data.get("state", {}),
        actions=step_data.get("action", {}),
        text=language_data[...][0],
        embodiment=embodiment_tag,
    )
```

---

## 6. N1.5 vs N1.6 비교

### 6.1 아키텍처 비교

| 컴포넌트 | N1.5 | N1.6 |
|----------|------|------|
| **Dataset** | 단일 `dataset.py` (1251 lines) | 모듈화된 구조 |
| | | - `lerobot_episode_loader.py` |
| | | - `sharded_single_step_dataset.py` |
| | | - `sharded_mixture_dataset.py` |
| **데이터 단위** | Episode-level | Step-level |
| **Sharding** | 없음 | Balanced sharding (기본 1024 steps/shard) |
| **Processor** | Transform 기반 | `StateActionProcessor` (통합 처리) |

### 6.2 State/Action 처리 비교

| 항목 | N1.5 | N1.6 |
|------|------|------|
| **정규화** | Transform 체인 | 3가지 전략 (min_max, mean_std, sin_cos) |
| **Action 표현** | Absolute만 | Relative + Absolute (configurable) |
| **Statistics** | `stats.json` 1개 | 2개: `stats.json` + `relative_stats.json` |
| **State-Action 연동** | 분리됨 | 통합 (`StateActionProcessor`) |

### 6.3 Video 처리 비교

| 항목 | N1.5 | N1.6 |
|------|------|------|
| **Backend** | decord 고정 | Configurable (torchcodec 기본) |
| **Augmentation** | torchvision만 | torchvision + albumentations |
| **크기 조정** | 고정 | Dynamic (shortest_edge, crop_fraction) |

### 6.4 분산 학습 비교

| 항목 | N1.5 | N1.6 |
|------|------|------|
| **Multi-GPU** | 제한적 | Full support |
| **Shard 캐싱** | 없음 | Background caching |
| **데이터 균형** | 수동 | Balanced sharding 자동화 |

---

## 7. ActionChunk와 Pose 클래스

### 7.1 클래스 계층 구조

```
Pose (abstract)
├── JointPose          # Joint space (simple subtraction)
└── EndEffectorPose    # Cartesian space (SE(3) transformation)

ActionChunk[PoseType] (generic)
├── JointActionChunk[JointPose]
└── EndEffectorActionChunk[EndEffectorPose]
```

### 7.2 JointPose

**파일**: `gr00t/data/state_action/pose.py:159-295`

```python
class JointPose(Pose):
    """Joint space 로봇 설정"""
    pose_type = "joint"

    def __init__(self, joints: np.ndarray, joint_names: list | None = None):
        self.joints = np.array(joints, dtype=np.float64)
        self.joint_names = joint_names or [f"joint_{i}" for i in range(len(joints))]

    def _compute_relative(self, other):
        """단순 뺄셈: self - other"""
        relative_joints = self.joints - other.joints
        return JointPose(joints=relative_joints, joint_names=self.joint_names)
```

### 7.3 EndEffectorPose

**파일**: `gr00t/data/state_action/pose.py:297-683`

```python
class EndEffectorPose(Pose):
    """Cartesian space end-effector pose"""
    pose_type = "end_effector"

    def __init__(
        self,
        translation: np.ndarray | None = None,
        rotation: np.ndarray | None = None,
        rotation_type: str | None = None,      # quat, euler, rotvec, matrix, rot6d
        rotation_order: str | None = None,     # wxyz, xyzw, xyz, zyx, ...
        homogeneous: np.ndarray | None = None, # 4x4 matrix
        degrees: bool = True,
    ):
        # scipy.spatial.transform.Rotation 내부 사용
        self._translation = np.array(translation) if translation else np.zeros(3)
        self._rotation = Rotation.from_...(rotation)

    def _compute_relative(self, other):
        """SE(3) 변환: T_relative = T_other^{-1} @ T_self"""
        T_self = self.homogeneous
        T_other = other.homogeneous
        T_relative = relative_transformation(T_other, T_self)
        return EndEffectorPose(homogeneous=T_relative)

    @property
    def homogeneous(self) -> np.ndarray:
        """4x4 homogeneous transformation matrix"""
        H = np.eye(4)
        H[:3, :3] = self._rotation.as_matrix()
        H[:3, 3] = self._translation
        return H
```

### 7.4 JointActionChunk

**파일**: `gr00t/data/state_action/action_chunking.py:194-392`

```python
class JointActionChunk(ActionChunk[JointPose]):
    def relative_chunking(self, reference_frame: JointPose | None = None):
        """모든 pose에서 reference 뺄셈"""
        ref_pose = reference_frame or self._poses[0]
        relative_poses = [pose - ref_pose for pose in self._poses]
        return JointActionChunk(relative_poses, times=self.times)

    def to_absolute_chunking(self, reference_frame: JointPose):
        """reference에 모든 relative pose 덧셈"""
        absolute_poses = []
        for relative_pose in self._poses:
            absolute_joints = reference_frame.joints + relative_pose.joints
            absolute_poses.append(JointPose(absolute_joints))
        return JointActionChunk(absolute_poses, times=self.times)

    def to(self, action_format: ActionFormat) -> np.ndarray:
        if action_format == ActionFormat.DEFAULT:
            return np.array([pose.joints for pose in self._poses])
```

### 7.5 EndEffectorActionChunk

**파일**: `gr00t/data/state_action/action_chunking.py:395-643`

```python
class EndEffectorActionChunk(ActionChunk[EndEffectorPose]):
    def relative_chunking(self, reference_frame: EndEffectorPose | None = None):
        """SE(3) relative: T_rel = T_ref^{-1} @ T_abs"""
        ref_pose = reference_frame or self._poses[0]
        relative_poses = [pose - ref_pose for pose in self._poses]
        return EndEffectorActionChunk(relative_poses, times=self.times)

    def to_absolute_chunking(self, reference_frame: EndEffectorPose):
        """SE(3) absolute: T_abs = T_ref @ T_rel"""
        T_ref = reference_frame.homogeneous
        absolute_poses = []
        for relative_pose in self._poses:
            T_relative = relative_pose.homogeneous
            T_absolute = T_ref @ T_relative
            absolute_poses.append(EndEffectorPose(homogeneous=T_absolute))
        return EndEffectorActionChunk(absolute_poses, times=self.times)

    def to(self, action_format: ActionFormat) -> np.ndarray:
        if action_format == ActionFormat.DEFAULT:
            return np.array([pose.homogeneous for pose in self._poses])  # (N, 4, 4)
        elif action_format == ActionFormat.XYZ_ROT6D:
            return np.array([pose.xyz_rot6d for pose in self._poses])    # (N, 9)
        elif action_format == ActionFormat.XYZ_ROTVEC:
            return np.array([pose.xyz_rotvec for pose in self._poses])   # (N, 6)
```

---

## 8. Configuration 상세

### 8.1 Embodiment Config 예시 (LIBERO)

**파일**: `examples/LIBERO/modality.json`

```json
{
    "state": {
        "x": {"start": 0, "end": 1},
        "y": {"start": 1, "end": 2},
        "z": {"start": 2, "end": 3},
        "roll": {"start": 3, "end": 4},
        "pitch": {"start": 4, "end": 5},
        "yaw": {"start": 5, "end": 6},
        "gripper": {"start": 6, "end": 8}
    },
    "action": {
        "x": {"start": 0, "end": 1},
        "y": {"start": 1, "end": 2},
        ...
    },
    "video": {
        "image": {"original_key": "observation.images.image"},
        "wrist_image": {"original_key": "observation.images.wrist_image"}
    }
}
```

### 8.2 ActionConfig 예시

```python
# gr00t/configs/data/embodiment_configs.py

# GR1: 암시적 매핑 (action key = state key)
"action": ModalityConfig(
    delta_indices=list(range(16)),
    modality_keys=["left_arm", "right_arm", "left_gripper", "right_gripper"],
    action_configs=[
        ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
        ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
        ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
        ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
    ],
)

# BEHAVIOR_R1_PRO: 명시적 매핑 (action key != state key)
"action": ModalityConfig(
    delta_indices=list(range(16)),
    modality_keys=["left_arm", "right_arm", "waist", "left_hand", "right_hand"],
    action_configs=[
        ActionConfig(
            rep=ActionRepresentation.RELATIVE,
            type=ActionType.NON_EEF,
            format=ActionFormat.DEFAULT,
            state_key="arm_left_qpos"  # action "left_arm" → state "arm_left_qpos"
        ),
        ...
    ],
)
```

### 8.3 Gr00tN1d6Processor Config

```python
# gr00t/model/gr00t_n1d6/processing_gr00t_n1d6.py:107-133

class Gr00tN1d6Processor(BaseProcessor):
    def __init__(
        self,
        modality_configs: dict[str, dict[str, ModalityConfig]],
        statistics: dict | None = None,

        # State/Action 처리
        use_percentiles: bool = False,        # q01/q99 vs min/max
        clip_outliers: bool = True,           # [-1, 1] 클리핑
        apply_sincos_state_encoding: bool = False,
        use_relative_action: bool = False,    # RELATIVE action 활성화

        # 이미지 처리
        image_crop_size: list[int] = None,
        image_target_size: list[int] = None,
        shortest_image_edge: int = 512,
        crop_fraction: float = 0.95,
        random_rotation_angle: int | None = None,
        color_jitter_params: dict | None = None,
        use_albumentations: bool = False,

        # 모델 설정
        model_name: str = "nvidia/Eagle-Block2A-2B-v2",
        max_state_dim: int = 29,
        max_action_dim: int = 29,
        max_action_horizon: int = 40,
    ):
```

---

## 9. 핵심 파일 참조

| 파일 | 역할 | 주요 라인 |
|------|------|-----------|
| `gr00t/data/types.py` | ActionConfig, ModalityConfig, VLAStepData 정의 | 18-103 |
| `gr00t/data/state_action/state_action_processor.py` | Relative ↔ Absolute 변환 핵심 | 294-487, 600-679 |
| `gr00t/data/state_action/action_chunking.py` | ActionChunk 클래스 (JointActionChunk, EndEffectorActionChunk) | 14-643 |
| `gr00t/data/state_action/pose.py` | Pose 클래스 (JointPose, EndEffectorPose) | 86-683 |
| `gr00t/model/gr00t_n1d6/processing_gr00t_n1d6.py` | Gr00tN1d6Processor (전처리/후처리) | 107-525 |
| `gr00t/policy/gr00t_policy.py` | Policy inference 진입점 | 46-417 |
| `gr00t/data/dataset/sharded_single_step_dataset.py` | Step-level 데이터셋 | 66-275 |
| `gr00t/data/dataset/lerobot_episode_loader.py` | Episode 데이터 로딩 | - |
| `gr00t/configs/data/embodiment_configs.py` | 로봇별 action config 예시 | - |

---

## 10. 수학적 요약

### Joint Space (NON_EEF)

```
Training (absolute → relative):
    relative_action[t] = absolute_action[t] - reference_state[-1]

Inference (relative → absolute):
    absolute_action[t] = reference_state[-1] + relative_action[t]
```

### End-Effector Space (EEF)

```
Training (absolute → relative):
    T_relative = T_reference^{-1} @ T_absolute

Inference (relative → absolute):
    T_absolute = T_reference @ T_relative

Where:
    T = 4x4 homogeneous transformation matrix
    T^{-1} = [R^T  -R^T*t]
             [0      1  ]
```

### 정규화

```
Min-Max:
    normalized = (x - min) / (max - min) * 2 - 1    # → [-1, 1]
    denormalized = (normalized + 1) / 2 * (max - min) + min

Mean-Std:
    normalized = (x - mean) / std
    denormalized = normalized * std + mean
```
