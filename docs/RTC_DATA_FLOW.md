# RTC (Real-Time Chunking) 데이터 플로우 분석

## 핵심 버그 (2026-01-22 발견)

**prev_action이 denormalized (물리 단위) 상태로 서버에 전달되지만,
모델 내부는 normalized 공간에서 동작함 → action 값이 완전히 다른 스케일 → 로봇이 튐!**

---

## 전체 데이터 플로우

### Phase 1: Client → Server (Observation + prev_action 전송)

```
Client (async_inference.py)
│
├─ 1. prev_action 저장 (이전 inference 결과)
│     self.prev_action = action_chunk
│     형태: {"action.right_arm_joints": (40, 7), "action.left_arm_joints": (40, 7), ...}
│     ⚠️  이 값은 DENORMALIZED (물리 단위: 라디안 등)
│
├─ 2. observation에 prev_action 병합
│     policy_obs = {**self.prev_action, **policy_obs}
│     결과: {"action.right_arm_joints": ..., "video": {...}, "state": {...}, ...}
│
├─ 3. GR00TN16Policy.get_action(policy_obs) 호출
│     → PolicyClient._get_action(observation, options) → ZMQ 전송
│
└─ Server 수신
```

### Phase 2: Server - prev_action 추출 (gr00t_policy.py)

```
Gr00tPolicy._get_action(observation, options)
│
├─ Step 1-3: observation 전처리 (video/state/language 처리)
│     → processor → collate_fn → collated_inputs (normalized state)
│
├─ Step 4: prev_action 추출
│     flat_action_keys = [k for k in observation.keys() if k.startswith("action.")]
│     → action_dict = {"right_arm_joints": (40, 7), ...}  ← DENORMALIZED!
│
│     ⚠️ KEY ORDER: modality_config 순서 사용 (수정됨)
│     action_key_order = self.modality_configs["action"].modality_keys
│     → ['right_arm_joints', 'left_arm_joints', 'right_hand_joints', 'left_hand_joints', ...]
│
│     prev_action_tensor = concat(action_arrays, dim=-1)
│     shape: (1, 40, 48)  ← 모든 joint 합쳐서 48차원
│     ⚠️ 이 텐서는 DENORMALIZED 상태!
│
│     collated_inputs["inputs"]["action"] = prev_action_tensor
│
├─ Step 4.5: RTC config 추출
│     rtc_config = {"overlap_steps": 32, "frozen_steps": 2}
│     collated_inputs["inputs"]["rtc_config"] = rtc_config
│
└─ Step 5: model.get_action(**collated_inputs)
```

### Phase 3: Model 내부 - RTC 로직 (gr00t_n1d6.py)

```
ActionHead.get_action(backbone_output, action_input)
│
├─ prev_actions 추출
│     prev_actions = action_input.get("action", ...)
│     shape: (1, 40, 48)
│     ⚠️ 여전히 DENORMALIZED! (물리 단위)
│
├─ actions 초기화 (NORMALIZED 공간)
│     actions = torch.randn(size=(B, action_horizon, action_dim))
│     shape: (1, 40, 128)  ← max_action_dim=128
│     ⚠️ 이것은 NORMALIZED 공간의 noise!
│
├─ RTC 오버라이드
│     full_overlap_segment = prev_actions[:, -32:, :]  # 마지막 32 steps
│     shape: (1, 32, 48)  ← DENORMALIZED 값!
│
│     actions[:, :32, :48] = full_overlap_segment
│     ⚠️⚠️⚠️ DENORMALIZED 값을 NORMALIZED 공간에 복사!!! ⚠️⚠️⚠️
│     → 예: 정규화된 범위 [-1, 1] 에 물리값 [-3.14, 3.14] 가 들어감
│     → 모델이 완전히 이상한 초기값에서 시작
│
├─ Velocity mask 설정
│     vel_strength[:, :2, :] = 0.0          # frozen (2 steps)
│     vel_strength[:, 2:32, :] = ramp       # ramp up
│     vel_strength[:, 32:, :] = 1.0         # future
│
├─ Denoising loop (4 steps)
│     for t in range(4):
│         pred_velocity = model(actions, ...)
│         actions = actions + dt * pred_velocity * vel_strength
│
│         # Hard reset frozen steps
│         actions[:, :2, :48] = frozen_segment_ref  ← DENORMALIZED!
│
│     ⚠️ frozen steps는 denormalized 값이 유지됨
│     ⚠️ ramp steps는 denormalized 초기값 + 약간의 velocity
│     ⚠️ future steps는 noise에서 시작해서 정상적으로 denoised
│     → 결과: actions 텐서가 일관성 없는 스케일 혼합
│
└─ return actions  # shape: (1, 40, 128), NORMALIZED 공간이어야 하지만 섞여있음
```

### Phase 4: Server - Action 디코딩 (gr00t_policy.py)

```
Gr00tPolicy._get_action (계속)
│
├─ normalized_action = model_pred["action_pred"]  # (1, 40, 128)
│     ⚠️ 이 값은 normalized space라고 가정하지만, 실제로는 섞여있음!
│
├─ decode_action(normalized_action, embodiment_tag, batched_states)
│     │
│     ├─ 1. Split: (1, 40, 128) → per-key arrays
│     │     action[:, :40, 0:7]   → "right_arm_joints" (1, 40, 7)
│     │     action[:, :40, 7:14]  → "left_arm_joints"  (1, 40, 7)
│     │     action[:, :40, 14:29] → "right_hand_joints" (1, 40, 15)
│     │     action[:, :40, 29:44] → "left_hand_joints"  (1, 40, 15)
│     │     action[:, :40, 44:46] → "neck_joints"       (1, 40, 2)
│     │     action[:, :40, 46:48] → "waist_joints"      (1, 40, 2)
│     │     (48:128은 padding, 무시)
│     │
│     ├─ 2. Denormalize (unapply_action)
│     │     각 joint group에 대해:
│     │     - minmax: value * (max - min) + min
│     │     - 또는 meanstd: value * std + mean
│     │
│     │     ⚠️ overlap region은 이미 denormalized 값인데 한번 더 denormalize됨!
│     │     → 예: 값이 1.5 (radian) → denorm → 완전히 다른 값!
│     │
│     └─ 3. Relative → Absolute (if configured)
│           if use_relative_action:
│             absolute = relative + reference_state[-1]
│
│     결과: {"right_arm_joints": (1, 40, 7), ...}  # DENORMALIZED
│
└─ return casted_action  # float32, DENORMALIZED
```

### Phase 5: Client - Action 수신 및 저장

```
GR00TN16Policy.get_action (계속)
│
├─ action, info = self._client.get_action(observation, options)
│     action = {"right_arm_joints": (1, 40, 7), ...}  # DENORMALIZED
│
├─ _normalize_action_keys(action)
│     → {"action.right_arm_joints": (40, 7), ...}  # B차원 squeeze
│
└─ return normalized (name만 변경, 값은 그대로 DENORMALIZED)
```

```
AsyncInferenceWorker._run_inference (계속)
│
├─ action_chunk = self.policy.get_action(policy_obs)
│     = {"action.right_arm_joints": (40, 7), ...}  # DENORMALIZED
│
├─ self.prev_action = action_chunk  ← 다음 inference에서 이것을 보냄
│     ⚠️ DENORMALIZED 값이 다시 서버로 전송됨!
│
└─ convert_action_to_array(action_chunk, ...)
     → concatenated_actions: (40, 48)  # 실행용 배열
```

---

## 문제점 요약

### ⚠️ 핵심 버그: Normalization Space 불일치

| 단계 | 데이터 | 공간 | 문제 |
|------|--------|------|------|
| Model output | action_pred | **Normalized** | 정상 |
| decode_action | unnormalized | **Denormalized** | 정상 |
| Client 저장 | prev_action | **Denormalized** | - |
| Server 수신 | prev_action | **Denormalized** | - |
| Model RTC init | actions[:, :overlap] | **Denormalized** → Normalized 공간에 삽입 | ⚠️ **BUG!** |
| Model denoising | actions | 혼합 (일부 denorm, 일부 noise) | ⚠️ |
| decode_action 재적용 | 다시 denormalize | 이중 denormalize | ⚠️ **BUG!** |

### N1.5에서는 왜 동작했나?

N1.5에서는 `action_pred` (normalized 값)를 직접 RTC에 사용:
```python
# N1.5: action_input에서 action_pred를 가져옴 (normalized!)
prev_actions = action_input.get("action", action_input.get("action_pred", None))
```
N1.5에서는 action_pred가 model output 그대로이므로 normalized space.
N1.6에서는 client에서 보내온 denormalized 값이 "action" key에 들어감.

---

## 수정 방안

### 방안 A: Server에서 prev_action을 re-normalize (권장)

`gr00t_policy.py`에서 prev_action을 모델에 전달하기 전에 다시 normalize:

```python
if action_dict:
    # 1. Concatenate per-key arrays
    prev_action_np = np.concatenate(action_arrays, axis=-1)  # (1, 40, 48)

    # 2. Re-normalize: denormalized → normalized
    # prev_action은 물리 단위이므로, encode_action으로 다시 normalize
    renormalized = self.processor.encode_action(
        prev_action_np, self.embodiment_tag, batched_states
    )

    # 3. Pad to max_action_dim (128)
    padded = np.zeros((B, T, self.model.config.max_action_dim))
    padded[:, :, :48] = renormalized

    prev_action_tensor = torch.from_numpy(padded).to(device, dtype=bfloat16)
    collated_inputs["inputs"]["action"] = prev_action_tensor
```

### 방안 B: Server에서 normalized action_pred도 함께 반환

Server가 decoded action과 함께 raw normalized output도 반환:
```python
return casted_action, {"action_pred_normalized": normalized_action.cpu().numpy()}
```
Client가 normalized 버전을 prev_action으로 저장.

### 방안 C: Client에서 normalize 후 전송

Client가 prev_action을 저장할 때 normalize 파라미터로 변환 후 전송.
(Client에 normalize 파라미터가 없으므로 비현실적)

---

## Action Key 순서 정리

### Modality Config 순서 (올바른 순서)
```
['right_arm_joints', 'left_arm_joints', 'right_hand_joints', 'left_hand_joints', 'neck_joints', 'waist_joints']
```

### 이 순서가 사용되는 곳
1. **Training** (processing_gr00t_n1d6.py): `action_keys` 순서로 concat
2. **Inference output** (processing_gr00t_n1d6.py decode_action): 같은 순서로 split
3. **prev_action concat** (gr00t_policy.py): modality_config 순서로 concat ✅ (수정됨)

### Dimension Layout (concat 후)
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

---

## Action Horizon 정리

| 설정 | 값 | 설명 |
|------|-----|------|
| Modality config delta_indices | 40 | 학습 시 action horizon |
| Model config action_horizon | 50 (⚠️ 잘못됨) | 모델 저장 시 설정값 |
| Client config action_horizon | 40 | 클라이언트 기본값 |
| max_action_horizon (training) | 40 | padding 용 |

**문제**: 모델 config에 저장된 action_horizon이 modality config와 불일치.
**해결**: 서버 시작 시 `--action-horizon 40`으로 오버라이드.

---

## Normalization 방식

### MinMax Normalization (기본)
```
normalized = (value - min) / (max - min) * 2 - 1    # → [-1, 1]
denormalized = (normalized + 1) / 2 * (max - min) + min
```

### MeanStd Normalization (mean_std_embedding_keys에 해당하는 key만)
```
normalized = (value - mean) / std
denormalized = value * std + mean
```

### Relative Action (use_relative_action=True일 때)
```
# encode (학습/입력):
relative = absolute - reference_state[-1]
normalized = normalize(relative)

# decode (출력):
relative = denormalize(normalized)
absolute = relative + reference_state[-1]
```

---

## 수정 후 정상 플로우 (방안 A 적용 시)

```
1. Client: prev_action (denormalized) 전송
2. Server: prev_action 수신 → RE-NORMALIZE → normalized prev_action
3. Server: collated_inputs["inputs"]["action"] = normalized_prev_action
4. Model: actions[:, :overlap, :48] = normalized_prev_action  ← 같은 공간!
5. Model: denoising loop (모든 값이 normalized 공간)
6. Model: return action_pred (normalized)
7. Server: decode_action → denormalized
8. Client: 저장 및 실행
```
