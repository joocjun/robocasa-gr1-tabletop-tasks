# RTC (Real-Time Chunking) - GR00T N1.6

## 개요

RTC는 연속적인 action prediction 간의 temporal consistency를 유지하기 위한 기법.
이전 inference의 action prediction을 다음 inference의 warm-start로 사용하여 action trajectory의 연속성을 보장한다.

RTC 없이 매번 random noise에서 시작하면 action trajectory 간 discontinuity가 발생하여 로봇 동작이 jerky해짐.

---

## 설정 파라미터

| 파라미터 | 설명 | 권장값 |
|---------|------|--------|
| `overlap_steps` | 이전 action에서 재사용할 스텝 수 | action_horizon - execution_horizon |
| `frozen_steps` | 완전히 고정할 스텝 수 (velocity=0) | 2~8 |
| `ramp_rate` | frozen→free 전환 속도 (높을수록 빠른 전환) | 10.0 |

### RTC 영역 분할

```
action_horizon = 40, overlap_steps = 32, frozen_steps = 2 일 때:

Step index:  [0, 1, 2, 3, ..., 31, 32, 33, ..., 39]
             └────┘ └───────────┘  └──────────────┘
             frozen   ramp (0→1)     future (vel=1)
             (vel=0)  (30 steps)     (8 steps)
```

- **Frozen**: 이전 action을 그대로 유지 (denoising에서도 hard reset)
- **Ramp**: 이전 action → 새 prediction으로 점진적 전환
- **Future**: 완전히 새로 생성

### Ramp Function

```python
w_ramp = 1 - exp(-ramp_rate * t)  # t: 0→1 (linspace)
```

- `ramp_rate=10.0`: 빠른 전환 (0.3 지점에서 ~95%)
- `ramp_rate=5.0`: 중간
- `ramp_rate=2.0`: 느린 전환

---

## 데이터 플로우

### 전체 흐름 (현재 구현)

```
1. Client: prev_action (denormalized, 물리 단위) 전송
2. Server: prev_action 수신 → RE-NORMALIZE (apply_action) → normalized
3. Server: collated_inputs["inputs"]["action"] = normalized_prev_action (padded to 128)
4. Model:  actions[:, :overlap, :48] = normalized_prev_action
5. Model:  denoising loop (velocity masking + frozen hard reset)
6. Model:  return action_pred (normalized)
7. Server: decode_action → denormalized
8. Client: 저장 및 실행
```

### Phase 1: Client → Server

```
AsyncInferenceWorker (async_inference.py)
│
├─ self.prev_action = action_chunk  (이전 inference 결과, DENORMALIZED)
│   형태: {"action.right_arm_joints": (40, 7), ...}
│
├─ policy_obs = {**self.prev_action, **policy_obs}
│   → observation에 prev_action 병합
│
└─ ZMQ 전송 → Server
```

### Phase 2: Server - prev_action 추출 및 Re-normalization

```
Gr00tPolicy._get_action(observation, options)  [gr00t_policy.py]
│
├─ Step 1-3: observation 전처리 (video/state/language)
│   → processor → collate_fn → collated_inputs
│
├─ batched_states 계산 (RTC 및 decode_action에서 공용)
│
├─ Step 4: prev_action 추출
│   ├─ nested format: observation["action"] = {"right_arm_joints": ...}
│   └─ flat format: observation["action.right_arm_joints"] = ...
│
│   Key order: modality_configs["action"].modality_keys
│   → ['right_arm_joints', 'left_arm_joints', 'right_hand_joints',
│      'left_hand_joints', 'neck_joints', 'waist_joints']
│
│   ★ RE-NORMALIZE: apply_action(denormalized) → normalized
│   ★ PAD: (B, T, 48) → (B, T, 128)
│   → collated_inputs["inputs"]["action"] = prev_action_tensor
│
├─ Step 4.5: RTC config 추출 (options에서)
│   → collated_inputs["inputs"]["rtc_config"] = {overlap_steps, frozen_steps, ramp_rate}
│
├─ Step 5: model.get_action(**collated_inputs)
│
└─ Step 6: decode_action(action_pred, embodiment_tag, batched_states)
    → denormalized action 반환
```

### Phase 3: Model - RTC 로직

```
ActionHead.get_action_with_features(...)  [gr00t_n1d6.py]
│
├─ actions = randn(B, action_horizon, max_action_dim)  ← noise 초기화
│
├─ RTC Setup (rtc_config 또는 static config에서 파라미터 결정)
│   ├─ full_overlap_segment = prev_actions[:, -overlap_steps:, :]
│   ├─ actions[:, :overlap, :48] = full_overlap_segment  ← normalized!
│   ├─ frozen_segment_ref = full_overlap_segment[:, :frozen_steps, :]
│   ├─ vel_strength mask 생성 (frozen=0, ramp=0→1, future=1)
│   └─ print "[RTC] Active: overlap=X, frozen=Y"
│
├─ Denoising loop (num_inference_timesteps=4)
│   for t in range(4):
│       pred_velocity = model_forward(actions, t)
│       actions = actions + dt * pred_velocity * vel_strength
│       actions[:, :frozen_steps, :48] = frozen_segment_ref  ← hard reset
│
└─ return {"action_pred": actions}
```

---

## Action Dimension Layout

```
Index  0-6:   right_arm_joints (7)
Index  7-13:  left_arm_joints (7)
Index 14-28:  right_hand_joints (15)
Index 29-43:  left_hand_joints (15)
Index 44-45:  neck_joints (2)
Index 46-47:  waist_joints (2)
─────────────────────────────
Total: 48 dims (actual action)
Index 48-127: zero padding (max_action_dim=128)
```

이 순서는 `modality_configs["action"].modality_keys`에 의해 결정되며,
학습(concat), 추론 출력(split), prev_action(concat) 모두 동일한 순서를 사용한다.

---

## Normalization

### MinMax (기본)
```
encode: normalized = (value - min) / (max - min) * 2 - 1    # → [-1, 1]
decode: value = (normalized + 1) / 2 * (max - min) + min
```

### MeanStd (mean_std_embedding_keys에 해당하는 key)
```
encode: normalized = (value - mean) / std
decode: value = normalized * std + mean
```

### Relative Action (use_relative_action=True)
```
encode: relative = absolute - reference_state[-1]  →  normalize(relative)
decode: denormalize(normalized)  →  absolute = relative + reference_state[-1]
```

Server의 re-normalization은 `apply_action()`을 사용하며,
이것은 absolute→relative 변환(설정된 경우) + normalize를 수행한다.

---

## Action Horizon 주의사항

| 설정 | 값 | 설명 |
|------|-----|------|
| Modality config delta_indices | 40 | 학습 시 실제 action horizon |
| Model config action_horizon | 50 (잘못 저장됨) | 모델 checkpoint의 config.json |
| Client config action_horizon | 40 | 클라이언트 기본값 |

모델 checkpoint에 저장된 action_horizon이 실제 학습 설정과 다를 수 있음.
서버 시작 시 `--action-horizon 40`으로 오버라이드 필요.

---

## 사용법

### 서버 실행

```bash
# RTC + action_horizon override
uv run python -m gr00t.eval.run_gr00t_server \
    --model-path /path/to/checkpoint \
    --embodiment-tag NEW_EMBODIMENT \
    --device cuda:0 \
    --host 0.0.0.0 --port 5555 \
    --action-horizon 40 \
    --rtc-overlap-steps 32 \
    --rtc-frozen-steps 2 \
    --rtc-ramp-rate 10.0

# RTC 비활성화 (기본값)
uv run python -m gr00t.eval.run_gr00t_server \
    --model-path /path/to/checkpoint \
    --embodiment-tag NEW_EMBODIMENT \
    --action-horizon 40
```

### 클라이언트 (동적 RTC config)

클라이언트에서 options로 RTC 파라미터를 동적으로 전달할 수도 있음:
```python
options = {
    "rtc_overlap_steps": 32,
    "rtc_frozen_steps": 2,
    "rtc_ramp_rate": 10.0,
}
action, info = client.get_action(observation, options=options)
```
동적 config가 서버의 static config보다 우선.

---

## N1.5 vs N1.6 차이점

| 항목 | N1.5 | N1.6 |
|------|------|------|
| prev_action 공간 | Normalized (model output 직접 사용) | Denormalized → Server에서 re-normalize |
| action_dim | 실제 dim만 사용 | max_action_dim=128 (padding) |
| Timestep 형태 | (B,) 또는 (B, T) | (B,)만 지원 |
| Training RTC | 지원 (t=1.0 conditioning) | 미지원 |
| Inference RTC | Velocity masking | Velocity masking (동일) |

### N1.6에서 re-normalization이 필요한 이유

N1.5: `action_pred` (normalized)를 직접 prev_action으로 재사용
```python
prev_actions = action_input.get("action", action_input.get("action_pred", None))
# → model output 그대로이므로 normalized space
```

N1.6: client가 denormalized action을 저장하고 다음 요청에 포함시킴
```python
self.prev_action = action_chunk  # denormalized (물리 단위)
policy_obs = {**self.prev_action, **policy_obs}  # 서버로 전송
```

따라서 server에서 `apply_action()`으로 re-normalize 후 모델에 전달해야 함.

---

## 트러블슈팅

### 서버 로그

RTC 상태는 요청마다 모델에서 출력:
- RTC 적용: `[RTC] Active: overlap=32, frozen=2`
- prev_actions 부족: `[RTC] Skipped: prev_actions has X steps, need >= Y`
- 첫 요청(prev_action 없음) 또는 RTC 미설정: 출력 없음

### RTC가 적용되지 않는 경우

1. **Client `--rtc` 플래그 확인** — 클라이언트에서 RTC를 켜야 prev_action이 전송됨
2. **서버 로그 확인** — `[RTC] Active` 출력 여부
3. **prev_actions 길이 부족** — `[RTC] Skipped: prev_actions has X steps, need >= Y`

### Action이 불연속/튀는 경우

1. **action_horizon 확인** — `--action-horizon 40` 설정했는지
2. **Re-normalization 동작 확인** — `apply_action()` 호출 여부
3. **Action key 순서** — `modality_configs["action"].modality_keys` 순서 사용하는지
4. **frozen_steps 조정** — 값을 높이면 더 안정적 (단, 반응 느려짐)
5. **overlap_steps 조정** — action_horizon에 가까울수록 안정적

### 관련 파일

| 파일 | 역할 |
|------|------|
| `gr00t/policy/gr00t_policy.py` | prev_action 추출, re-normalize, model 호출, decode |
| `gr00t/model/gr00t_n1d6/gr00t_n1d6.py` | RTC velocity masking, denoising loop |
| `gr00t/eval/run_gr00t_server.py` | 서버 CLI (action-horizon, rtc 옵션) |
| `policies/gr00t_n16_policy.py` | 클라이언트 policy (prev_action 저장/전송) |
| `modules/inference/async_inference.py` | async worker (prev_action 병합) |
