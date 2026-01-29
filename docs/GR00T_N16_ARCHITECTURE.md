# GR00T-N1.6 아키텍처 완전 가이드

이 문서는 GR00T-N1.6의 전체 동작 플로우를 학습과 인퍼런스로 나누어 설명합니다. 데이터 로딩부터 모델 출력까지 모든 코드 레벨 디테일을 다룹니다.

---

## 목차

1. [프로젝트 구조](#1-프로젝트-구조)
2. [핵심 데이터 타입](#2-핵심-데이터-타입)
3. [학습 플로우](#3-학습-플로우)
   - 3.1 [엔트리포인트](#31-엔트리포인트)
   - 3.2 [데이터 로딩](#32-데이터-로딩)
   - 3.3 [데이터 Transform & Normalization](#33-데이터-transform--normalization)
   - 3.4 [모델 Forward Pass](#34-모델-forward-pass)
   - 3.5 [Loss 계산](#35-loss-계산)
4. [인퍼런스 플로우](#4-인퍼런스-플로우)
   - 4.1 [Policy 초기화](#41-policy-초기화)
   - 4.2 [Observation → Action 변환](#42-observation--action-변환)
   - 4.3 [Action Decoding](#43-action-decoding)
5. [모델 아키텍처 상세](#5-모델-아키텍처-상세)
6. [Modality Config 가이드](#6-modality-config-가이드)
7. [파일 관계 다이어그램](#7-파일-관계-다이어그램)

---

## 1. 프로젝트 구조

```
gr00t-n16/
├── gr00t/
│   ├── configs/           # 설정 클래스 (data, model, training)
│   ├── data/              # 데이터 로딩 및 처리
│   │   ├── dataset/       # Dataset 구현
│   │   ├── state_action/  # State/Action 정규화
│   │   └── types.py       # 핵심 데이터 타입 정의
│   ├── model/             # 모델 아키텍처
│   │   ├── gr00t_n1d6/    # 메인 모델 (gr00t_n1d6.py, processing_gr00t_n1d6.py)
│   │   └── modules/       # 서브 모듈 (DiT, Eagle backbone 등)
│   ├── policy/            # 인퍼런스용 Policy 클래스
│   ├── experiment/        # 학습 오케스트레이션
│   └── eval/              # 평가 유틸리티
├── configs/               # Embodiment별 modality config (Python)
├── runner/                # 학습 실행 스크립트 및 YAML configs
└── scripts/               # 실행 가능한 스크립트
```

---

## 2. 핵심 데이터 타입

### 2.1 VLAStepData (`gr00t/data/types.py:36-57`)

모든 데이터 처리의 기본 단위. 하나의 타임스텝에서 필요한 모든 정보를 담습니다.

```python
@dataclass
class VLAStepData:
    images: dict[str, list[np.ndarray]]   # 카메라별 이미지: {"cam_left": [img1, img2, ...]}
    states: dict[str, np.ndarray]         # 상태: {"joint_positions": (T, D)}
    actions: dict[str, np.ndarray]        # 액션: {"joint_positions": (horizon, D)}
    text: str | None                       # 태스크 설명
    embodiment: EmbodimentTag              # 로봇 타입
    is_demonstration: bool = False         # True면 loss 계산 skip
    metadata: dict[str, Any]               # 추가 메타데이터
```

### 2.2 ModalityConfig (`gr00t/data/types.py:68-102`)

각 modality의 로딩 방식을 정의합니다.

```python
@dataclass
class ModalityConfig:
    delta_indices: list[int]           # 샘플링할 시간 offset (예: [0] = 현재만, [-1, 0] = 이전+현재)
    modality_keys: list[str]           # 로드할 키 (예: ["left_arm_joints", "right_arm_joints"])
    sin_cos_embedding_keys: list[str] | None = None   # sin/cos 인코딩 적용할 키
    mean_std_embedding_keys: list[str] | None = None  # mean/std 정규화할 키
    action_configs: list[ActionConfig] | None = None  # action별 상세 설정
```

### 2.3 ActionConfig (`gr00t/data/types.py:61-65`)

액션 표현 방식을 정의합니다.

```python
@dataclass
class ActionConfig:
    rep: ActionRepresentation      # ABSOLUTE, RELATIVE, DELTA
    type: ActionType               # EEF (end-effector) or NON_EEF (joint space)
    format: ActionFormat           # DEFAULT, XYZ_ROT6D, XYZ_ROTVEC
    state_key: str | None = None   # relative 변환 시 참조할 state key
```

**ActionRepresentation 종류:**
- `ABSOLUTE`: 절대 좌표/joint 값
- `RELATIVE`: 현재 상태 기준 상대값 (state[-1]과의 차이)
- `DELTA`: RELATIVE와 동일

**ActionType 종류:**
- `EEF`: End-effector 좌표 (SE(3) 변환 사용)
- `NON_EEF`: Joint space (단순 덧셈/뺄셈)

---

## 3. 학습 플로우

### 3.1 엔트리포인트

**파일:** `gr00t/experiment/launch_train.py`

```bash
# 실행 예시
torchrun --nproc_per_node=4 gr00t/experiment/launch_train.py \
  --base-model-path nvidia/GR00T-N1.6-3B \
  --dataset-path /path/to/dataset \
  --embodiment-tag NEW_EMBODIMENT \
  --modality-config-path configs/my_config.py \
  --max-steps 100000 \
  --global-batch-size 1024
```

**초기화 순서:**
1. `tyro` CLI로 config 파싱
2. `load_modality_configs()`로 외부 Python config 로드
3. `experiment.run(config)` 호출

**파일:** `gr00t/experiment/experiment.py:100-305`

```python
def run(config: Config):
    # 1. 분산 학습 초기화
    if dist.is_initialized():
        global_rank = dist.get_rank()
    elif "WORLD_SIZE" in os.environ:
        dist.init_process_group(backend="nccl")

    # 2. 모델/데이터셋/Collator 생성
    pipeline = MODEL_REGISTRY.get(type(config.model))(config, save_cfg_dir)
    pipeline.setup()
    model = pipeline.return_model()
    train_dataset, eval_dataset = pipeline.return_dataset()
    data_collator = pipeline.return_collator()
    processor = pipeline.return_processor()

    # 3. HuggingFace Trainer 설정
    training_args = TrainingArguments(
        max_steps=config.training.max_steps,
        per_device_train_batch_size=batch_size,
        learning_rate=config.training.learning_rate,
        bf16=True,
        deepspeed=deepspeed_config,
        ...
    )

    trainer = Gr00tTrainer(
        model=model,
        train_dataset=train_dataset,
        data_collator=data_collator,
    )

    # 4. 학습 시작
    trainer.train()
```

---

### 3.2 데이터 로딩

#### 3.2.1 Dataset Factory (`gr00t/data/dataset/factory.py`)

```python
class DatasetFactory:
    @staticmethod
    def build(processor) -> (train_dataset, eval_dataset):
        datasets = []
        for dataset_config in config.datasets:
            for path in dataset_config.dataset_paths:
                # 각 데이터셋에 대해 통계 계산
                statistics = compute_statistics(path)

                # ShardedSingleStepDataset 생성
                ds = ShardedSingleStepDataset(
                    dataset_path=path,
                    embodiment_tag=dataset_config.embodiment_tag,
                    modality_configs=modality_configs,
                    video_backend="torchcodec",
                    shard_size=1024,
                    episode_sampling_rate=0.1,
                )
                ds.processor = processor
                datasets.append((ds, dataset_config.mix_ratio))

        return ShardedMixtureDataset(datasets), None
```

#### 3.2.2 ShardedSingleStepDataset (`gr00t/data/dataset/sharded_single_step_dataset.py`)

LeRobot 형식 데이터를 single-step 단위로 로드합니다.

**핵심 메서드:**

```python
class ShardedSingleStepDataset:
    def __init__(self, ...):
        # Episode loader 초기화
        self.episode_loader = LeRobotEpisodeLoader(
            dataset_path=dataset_path,
            modality_configs=modality_configs,
            video_backend=video_backend,
        )
        # Shard 생성
        self.shard_dataset()

    def get_shard(self, idx: int) -> list:
        """하나의 shard에 포함된 모든 timestep을 로드"""
        episodes = self.sharded_episodes[idx]
        datapoints = []
        for ep_idx, step_indices in episodes:
            episode_data = self.episode_loader[ep_idx]  # 에피소드 로드
            for step_index in step_indices:
                datapoints.append(self.get_datapoint(episode_data, step_index))
        return datapoints

    def get_datapoint(self, episode_data, step_index) -> dict:
        """하나의 timestep 추출 후 processor 적용"""
        vla_step_data = extract_step_data(
            episode_data, step_index, self.modality_configs, self.embodiment_tag
        )
        messages = [{"type": MessageType.EPISODE_STEP.value, "content": vla_step_data}]
        return self.processor(messages)
```

#### 3.2.3 extract_step_data 함수 (`sharded_single_step_dataset.py:13-63`)

에피소드에서 하나의 timestep 데이터를 추출합니다.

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
        # delta_indices를 기반으로 로드할 인덱스 계산
        # 예: step_index=100, delta_indices=[0,1,2,...,15] → [100,101,...,115]
        indices_to_load = [step_index + delta for delta in config.delta_indices]

        for key in config.modality_keys:
            modality_data = episode_data[f"{modality}.{key}"].iloc[indices_to_load]

            if modality in ["state", "action"]:
                # (T, D) 형태로 stack
                step_data[modality][key] = np.vstack([...])
            else:
                # video, language는 list로 유지
                step_data[modality][key] = modality_data.tolist()

    return VLAStepData(
        images=step_data["video"],
        states=step_data["state"],
        actions=step_data["action"],
        text=step_data["language"][key][0],
        embodiment=embodiment_tag,
    )
```

---

### 3.3 데이터 Transform & Normalization

**파일:** `gr00t/data/state_action/state_action_processor.py`

#### 3.3.1 State 정규화 (`apply_state`, line 173-232)

```python
def apply_state(self, state: dict[str, np.ndarray], embodiment_tag: str) -> dict:
    normalized = {}

    for joint_group in self.modality_configs[embodiment_tag]["state"].modality_keys:
        # 전략 1: Sin/cos 인코딩 (차원이 2배가 됨)
        if joint_group in sin_cos_keys:
            normalized[joint_group] = apply_sin_cos_encoding(state[joint_group])

        # 전략 2: Mean/std 정규화
        elif joint_group in mean_std_keys:
            params = self.norm_params[embodiment_tag]["state"][joint_group]
            normalized[joint_group] = (state[joint_group] - params["mean"]) / params["std"]

        # 전략 3: Min/max 정규화 → [-1, 1]
        else:
            params = self.norm_params[embodiment_tag]["state"][joint_group]
            val = 2 * (state[joint_group] - params["min"]) / (params["max"] - params["min"]) - 1
            normalized[joint_group] = np.clip(val, -1.0, 1.0)

    return normalized
```

#### 3.3.2 Action 정규화 (`apply_action`, line 294-380)

```python
def apply_action(self, action: dict, embodiment_tag: str, state: dict | None = None) -> dict:
    action = deepcopy(action)

    # Step 1: Absolute → Relative 변환 (설정된 경우)
    for key, action_config in zip(modality_keys, action_configs):
        if action_config.rep == ActionRepresentation.RELATIVE and self.use_relative_action:
            # state_key 결정 (None이면 action key와 동일)
            state_key = action_config.state_key or key
            reference_state = state[state_key][-1]  # 마지막 state를 기준으로

            action[key] = self._convert_to_relative_action(
                action=action[key],
                reference_state=reference_state,
                action_type=action_config.type,    # EEF vs NON_EEF
                action_format=action_config.format,
            )

    # Step 2: 정규화 → [-1, 1]
    normalized = {}
    for joint_group in modality_keys:
        params = self.norm_params[embodiment_tag]["action"][joint_group]

        if joint_group in mean_std_keys:
            normalized[joint_group] = (action[joint_group] - params["mean"]) / params["std"]
        else:
            val = 2 * (action[joint_group] - params["min"]) / (params["max"] - params["min"]) - 1
            normalized[joint_group] = np.clip(val, -1.0, 1.0)

    return normalized
```

#### 3.3.3 Relative Action 변환 (line 600-638)

```python
def _convert_to_relative_action(self, action, reference_state, action_type, action_format):
    if action_type == ActionType.EEF:
        # SE(3) 변환 사용
        action_chunking = EndEffectorActionChunk([
            EndEffectorPose(translation=m[:3], rotation=m[3:], rotation_type="rot6d")
            for m in action
        ])
        reference_frame = EndEffectorPose(
            translation=reference_state[:3],
            rotation=reference_state[3:],
            rotation_type="rot6d",
        )
    elif action_type == ActionType.NON_EEF:
        # 단순 뺄셈
        action_chunking = JointActionChunk([JointPose(m) for m in action])
        reference_frame = JointPose(reference_state)

    relative = action_chunking.relative_chunking(reference_frame)
    return relative.to(action_format)
```

---

### 3.4 모델 Forward Pass

**파일:** `gr00t/model/gr00t_n1d6/gr00t_n1d6.py`

#### 3.4.1 전체 모델 구조

```
┌─────────────────────────────────────────────────────────────────┐
│                         Gr00tN1d6                               │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  Eagle Backbone                                          │  │
│  │  - Vision Encoder (InternViT)                            │  │
│  │  - Language Model (QWen2)                                │  │
│  │  → backbone_features: [B, seq_len, 2048]                 │  │
│  └──────────────────────────────────────────────────────────┘  │
│                              ↓                                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  Gr00tN1d6ActionHead                                      │  │
│  │  ┌────────────────────────────────────────────────────┐  │  │
│  │  │ State Encoder (CategorySpecificMLP)                │  │  │
│  │  │ state: [B, state_dim] → [B, 1, 1536]               │  │  │
│  │  └────────────────────────────────────────────────────┘  │  │
│  │  ┌────────────────────────────────────────────────────┐  │  │
│  │  │ Action Encoder (MultiEmbodimentActionEncoder)      │  │  │
│  │  │ action: [B, horizon, action_dim] → [B, horizon, 1536]│  │  │
│  │  └────────────────────────────────────────────────────┘  │  │
│  │  ┌────────────────────────────────────────────────────┐  │  │
│  │  │ DiT (Diffusion Transformer, 32 layers)             │  │  │
│  │  │ Cross-attention to backbone features               │  │  │
│  │  │ → model_output: [B, 1+horizon, 1536]               │  │  │
│  │  └────────────────────────────────────────────────────┘  │  │
│  │  ┌────────────────────────────────────────────────────┐  │  │
│  │  │ Action Decoder (CategorySpecificMLP)               │  │  │
│  │  │ → pred_actions: [B, horizon, action_dim]           │  │  │
│  │  └────────────────────────────────────────────────────┘  │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

#### 3.4.2 Model Forward (`gr00t_n1d6.py:580-597`)

```python
class Gr00tN1d6(PreTrainedModel):
    def forward(self, inputs: dict) -> BatchFeature:
        # 1. 입력 준비
        backbone_inputs, action_inputs = self.prepare_input(inputs)

        # 2. Backbone forward (Eagle)
        backbone_outputs = self.backbone(backbone_inputs)
        # backbone_outputs.backbone_features: [B, seq_len, 2048]

        # 3. Action head forward (Diffusion)
        action_outputs = self.action_head(backbone_outputs, action_inputs)

        return action_outputs  # {"loss": ..., "action_loss": ...}
```

#### 3.4.3 Action Head Forward (Training) (`gr00t_n1d6.py:148-256`)

```python
class Gr00tN1d6ActionHead(nn.Module):
    def forward(self, backbone_output: BatchFeature, action_input: BatchFeature):
        vl_embeds = backbone_output.backbone_features  # [B, seq_len, 2048]
        embodiment_id = action_input.embodiment_id     # [B]

        # 1. State 인코딩
        state_features = self.state_encoder(action_input.state, embodiment_id)
        # state_features: [B, 1, 1536]

        # 2. State dropout (학습 robustness)
        if self.state_dropout_prob > 0:
            do_dropout = torch.rand(B) < self.state_dropout_prob
            state_features = state_features * (1 - do_dropout) + self.mask_token * do_dropout

        # 3. Flow Matching: Noise 샘플링
        actions = action_input.action  # [B, horizon, action_dim]
        noise = torch.randn_like(actions)
        t = self.sample_time(B, device, dtype)  # Beta 분포에서 샘플
        t = t[:, None, None]

        # Linear interpolation: x_t = (1-t) * noise + t * action
        noisy_trajectory = (1 - t) * noise + t * actions
        velocity = actions - noise  # 예측해야 할 velocity

        # 4. Action 인코딩
        t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()
        action_features = self.action_encoder(noisy_trajectory, t_discretized, embodiment_id)
        # action_features: [B, horizon, 1536]

        # 5. Position embedding 추가 (optional)
        if self.config.add_pos_embed:
            pos_embs = self.position_embedding(torch.arange(horizon))
            action_features = action_features + pos_embs

        # 6. DiT forward (State + Action을 concat)
        sa_embs = torch.cat((state_features, action_features), dim=1)
        # sa_embs: [B, 1 + horizon, 1536]

        model_output = self.model(
            hidden_states=sa_embs,
            encoder_hidden_states=vl_embeds,  # Cross-attention target
            encoder_attention_mask=backbone_output.backbone_attention_mask,
            timestep=t_discretized,
        )

        # 7. Action 디코딩
        pred = self.action_decoder(model_output, embodiment_id)
        pred_actions = pred[:, -actions.shape[1]:]  # 마지막 horizon개

        return {"loss": loss, "action_loss": action_loss, ...}
```

---

### 3.5 Loss 계산

**파일:** `gr00t/model/gr00t_n1d6/gr00t_n1d6.py:246-248`

Flow Matching MSE Loss:

```python
# pred_actions: [B, horizon, action_dim] - 모델 예측 velocity
# velocity: [B, horizon, action_dim] - GT velocity = actions - noise
# action_mask: [B, horizon, action_dim] - 유효 액션 마스크

action_loss = F.mse_loss(pred_actions, velocity, reduction="none") * action_mask
loss = action_loss.sum() / (action_mask.sum() + 1e-6)
```

**핵심 포인트:**
- Flow Matching: `x_t = (1-t) * noise + t * target` 형태의 interpolation
- 모델은 velocity `v = target - noise`를 예측
- MSE loss로 velocity 예측 오차 계산
- `action_mask`로 padding 부분 제외

---

## 4. 인퍼런스 플로우

### 4.1 Policy 초기화

**파일:** `gr00t/policy/gr00t_policy.py:49-98`

```python
class Gr00tPolicy(BasePolicy):
    def __init__(self, embodiment_tag, model_path, device, strict=True):
        import gr00t.model  # 모델 등록

        # 1. 모델 로드
        model = AutoModel.from_pretrained(model_path)
        model.eval()
        model.to(device=device, dtype=torch.bfloat16)
        self.model = model

        # 2. Processor 로드 (statistics + modality configs 포함)
        self.processor = Gr00tN1d6Processor.from_pretrained(model_path)
        self.processor.eval()

        # 3. Embodiment 설정
        self.embodiment_tag = embodiment_tag
        self.modality_configs = self.processor.get_modality_configs()[embodiment_tag.value]
        self.collate_fn = self.processor.collator
```

### 4.2 Observation → Action 변환

**파일:** `gr00t/policy/gr00t_policy.py:310-455`

```python
def _get_action(self, observation: dict, options: dict | None = None):
    """
    Observation 형식:
    {
        "video": {"camera_left": np.ndarray[B, T, H, W, 3], ...},
        "state": {"joint_positions": np.ndarray[B, T, D], ...},
        "language": {"task": [["pick up the cup"], ...]}
    }
    """

    # Step 1: Unbatch (B개로 분리)
    unbatched = self._unbatch_observation(observation)

    # Step 2: VLAStepData로 변환 후 processor 적용
    processed_inputs = []
    for obs in unbatched:
        vla_step_data = VLAStepData(
            images=obs["video"],
            states=obs["state"],
            actions={},  # 인퍼런스에서는 action 없음
            text=obs["language"]["task"][0],
            embodiment=self.embodiment_tag,
        )
        messages = [{"type": MessageType.EPISODE_STEP.value, "content": vla_step_data}]
        processed_inputs.append(self.processor(messages))

    # Step 3: Collate
    collated_inputs = self.collate_fn(processed_inputs)
    collated_inputs = _rec_to_dtype(collated_inputs, dtype=torch.bfloat16)

    # Step 4: 모델 인퍼런스
    with torch.inference_mode():
        model_pred = self.model.get_action(**collated_inputs)

    normalized_action = model_pred["action_pred"].float()  # [B, horizon, action_dim]

    # Step 5: Action 디코딩 (denormalization + relative→absolute)
    unnormalized_action = self.processor.decode_action(
        normalized_action.cpu().numpy(),
        self.embodiment_tag,
        batched_states  # relative 변환에 필요
    )

    return {key: val.astype(np.float32) for key, val in unnormalized_action.items()}, {}
```

### 4.3 Action Decoding

**파일:** `gr00t/data/state_action/state_action_processor.py:382-487`

```python
def unapply_action(self, action, embodiment_tag, state=None):
    """
    Processing order (apply의 역순):
    1. Denormalize
    2. Relative → Absolute 변환 (설정된 경우)
    """

    # Step 1: Denormalize ([-1, 1] → 실제 범위)
    unnormalized = {}
    for joint_group in modality_keys:
        params = self.norm_params[embodiment_tag]["action"][joint_group]

        if joint_group in mean_std_keys:
            unnorm = action[joint_group] * params["std"] + params["mean"]
        else:
            # min-max 역변환
            unnorm = (action[joint_group] + 1) * (params["max"] - params["min"]) / 2 + params["min"]

        unnormalized[joint_group] = unnorm

    # Step 2: Relative → Absolute 변환
    for key, action_config in zip(modality_keys, action_configs):
        if action_config.rep == ActionRepresentation.RELATIVE and self.use_relative_action:
            state_key = action_config.state_key or key
            reference_state = state[state_key][-1]  # 마지막 state

            unnormalized[key] = self._convert_to_absolute_action(
                action=unnormalized[key],
                reference_state=reference_state,
                action_type=action_config.type,
                action_format=action_config.format,
            )

    return unnormalized
```

### 4.4 Diffusion Inference (Action Generation)

**파일:** `gr00t/model/gr00t_n1d6/gr00t_n1d6.py:288-437`

```python
def get_action_with_features(self, backbone_features, state_features, embodiment_id, ...):
    """Flow Matching 기반 action 생성"""

    # 1. 초기 noise 샘플링
    actions = torch.randn(B, horizon, action_dim)

    # 2. Denoising steps
    dt = 1.0 / self.num_inference_timesteps

    for t in range(self.num_inference_timesteps):
        t_cont = t / self.num_inference_timesteps
        t_discretized = int(t_cont * self.num_timestep_buckets)

        # Action 인코딩
        action_features = self.action_encoder(actions, t_discretized, embodiment_id)

        # State + Action concat
        sa_embs = torch.cat((state_features, action_features), dim=1)

        # DiT forward
        model_output = self.model(
            hidden_states=sa_embs,
            encoder_hidden_states=backbone_features,
            timestep=t_discretized,
        )

        pred = self.action_decoder(model_output, embodiment_id)
        pred_velocity = pred[:, -horizon:]

        # Euler integration: x_{t+1} = x_t + dt * v
        actions = actions + dt * pred_velocity

    return {"action_pred": actions}
```

---

## 5. 모델 아키텍처 상세

### 5.1 Eagle Backbone

**파일:** `gr00t/model/modules/eagle_backbone.py`

NVIDIA의 Vision-Language Model:
- Vision: InternViT (2B 파라미터)
- Language: Qwen2
- 출력: `backbone_features: [B, seq_len, 2048]`

### 5.2 DiT (Diffusion Transformer)

**파일:** `gr00t/model/modules/dit.py`

32-layer transformer with:
- Self-attention on state+action features
- Cross-attention to backbone features
- Adaptive Layer Normalization (timestep conditioning)

### 5.3 CategorySpecificMLP

**파일:** `gr00t/model/modules/embodiment_conditioned_mlp.py`

Multi-embodiment 지원을 위한 Embodiment-conditioned MLP:
- 각 embodiment별 별도 weight matrix
- `embodiment_id`로 선택

### 5.4 Config 파라미터

**파일:** `gr00t/configs/model/gr00t_n1d6.py`

```python
@dataclass
class Gr00tN1d6Config:
    backbone_embedding_dim: int = 2048     # Eagle 출력 차원
    hidden_size: int = 1536                # DiT hidden size
    input_embedding_dim: int = 1536        # State/Action embedding 차원

    max_state_dim: int = 29                # 최대 state 차원
    max_action_dim: int = 29               # 최대 action 차원
    action_horizon: int = 16               # Action 예측 horizon

    num_inference_timesteps: int = 10      # Diffusion inference steps
    num_timestep_buckets: int = 100        # Timestep discretization

    noise_beta_alpha: float = 1.5          # Beta 분포 alpha
    noise_beta_beta: float = 1.0           # Beta 분포 beta
```

---

## 6. Modality Config 가이드

### 6.1 Config 파일 예시

**파일:** `configs/allex_egostereo_ck40_config_absolute.py`

```python
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig
from gr00t.data.embodiment_configs import register_modality_config

allex_config = {
    "video": ModalityConfig(
        delta_indices=[0],  # 현재 프레임만
        modality_keys=["camera_ego_left", "camera_ego_right"],
    ),
    "state": ModalityConfig(
        delta_indices=[0],  # 현재 state만
        modality_keys=[
            "right_arm_joints",
            "left_arm_joints",
            "right_hand_joints",
            "left_hand_joints",
        ],
    ),
    "action": ModalityConfig(
        delta_indices=list(range(40)),  # 40-step horizon
        modality_keys=[
            "right_arm_joints",
            "left_arm_joints",
            "right_hand_joints",
            "left_hand_joints",
        ],
        action_configs=[
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,  # or RELATIVE
                type=ActionType.NON_EEF,            # Joint space
                format=ActionFormat.DEFAULT,
            ),
            ActionConfig(...),
            ActionConfig(...),
            ActionConfig(...),
        ],
    ),
    "language": ModalityConfig(
        delta_indices=[0],
        modality_keys=["annotation.human.task_description"],
    ),
}

register_modality_config(allex_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
```

### 6.2 필수 설정 항목

| 항목 | 설명 | 예시 |
|------|------|------|
| `delta_indices` | 시간 offset 리스트 | `[0]` (현재만), `list(range(16))` (16 steps) |
| `modality_keys` | 데이터셋의 키 이름들 | `["camera_left", "joint_positions"]` |
| `action_configs` | Action별 표현 방식 | `ActionConfig(rep=RELATIVE, type=NON_EEF)` |

---

## 7. 파일 관계 다이어그램

```
launch_train.py
  │
  └─→ experiment.py:run()
      │
      ├─→ MODEL_REGISTRY.get() → Gr00tN1d6Pipeline (setup.py)
      │   │
      │   ├─→ _create_model() → Gr00tN1d6 (gr00t_n1d6.py)
      │   │   │
      │   │   ├─→ EagleBackbone (eagle_backbone.py)
      │   │   │
      │   │   └─→ Gr00tN1d6ActionHead
      │   │       ├─→ CategorySpecificMLP (state_encoder)
      │   │       ├─→ MultiEmbodimentActionEncoder
      │   │       ├─→ DiT / AlternateVLDiT
      │   │       └─→ CategorySpecificMLP (action_decoder)
      │   │
      │   ├─→ _create_dataset() → DatasetFactory.build()
      │   │   │
      │   │   ├─→ ShardedSingleStepDataset
      │   │   │   └─→ LeRobotEpisodeLoader
      │   │   │
      │   │   └─→ ShardedMixtureDataset
      │   │
      │   └─→ _create_collator() → Gr00tN1d6DataCollator
      │       └─→ Gr00tN1d6Processor
      │           └─→ StateActionProcessor
      │
      └─→ Gr00tTrainer (trainer.py)
          └─→ HuggingFace Trainer 기반 학습


Inference Flow:

  Gr00tPolicy (gr00t_policy.py)
  │
  ├─→ __init__: AutoModel.from_pretrained() + Processor 로드
  │
  └─→ _get_action(observation)
      │
      ├─→ _unbatch_observation()
      │
      ├─→ processor(messages) → Normalize state, process images
      │
      ├─→ collate_fn() → Batch 생성
      │
      ├─→ model.get_action() → Diffusion inference
      │
      └─→ processor.decode_action() → Denormalize + Relative→Absolute
```

---

## 요약 테이블

| 단계 | 파일 | 함수/클래스 | 입력 → 출력 |
|------|------|-------------|-------------|
| **데이터 로드** | `sharded_single_step_dataset.py` | `get_shard()` | Episode → VLAStepData |
| **State 정규화** | `state_action_processor.py` | `apply_state()` | raw state → normalized [-1,1] |
| **Action 정규화** | `state_action_processor.py` | `apply_action()` | raw action → normalized + relative |
| **Collate** | `processing_gr00t_n1d6.py` | `Gr00tN1d6DataCollator` | List[dict] → BatchFeature |
| **Forward** | `gr00t_n1d6.py` | `Gr00tN1d6.forward()` | inputs → loss |
| **Loss** | `gr00t_n1d6.py` | `ActionHead.forward()` | pred_velocity vs velocity → MSE |
| **Inference** | `gr00t_n1d6.py` | `get_action_with_features()` | noise → action (diffusion) |
| **Decode** | `state_action_processor.py` | `unapply_action()` | normalized → raw absolute |
