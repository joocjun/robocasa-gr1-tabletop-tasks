# GR00T N1.6 Migration: Minimal Client Modification Approach

이 문서는 `inference_allex.py`를 거의 수정하지 않고, `policies/gr00t_policy.py`에 최소한의 수정으로 N1.6 모델을 사용하는 방법을 설명합니다.

## 목차

1. [목표](#1-목표)
2. [권장 접근법: 최소 수정](#2-권장-접근법-최소-수정)
3. [상세 구현](#3-상세-구현)
4. [잠재적 문제점](#4-잠재적-문제점)
5. [체크리스트](#5-체크리스트)

---

## 1. 목표

### 1.1 요구사항

- `inference_allex.py` **최소 수정** (가능하면 무수정)
- `policies/gr00t_policy.py` **수정 허용**
- N1.5 ↔ N1.6 **모델 전환 가능**

### 1.2 핵심 변경점 요약

| 컴포넌트 | 수정 범위 | 변경 내용 |
|----------|-----------|-----------|
| `inference_allex.py` | **없음** 또는 1줄 | `--policy gr00t_n16` 추가 (선택적) |
| `policies/gr00t_policy.py` | **~50줄** | N1.6 지원 추가 |
| `policies/__init__.py` | **1줄** | Export 추가 |

---

## 2. 권장 접근법: 최소 수정

### 2.1 Option A: 기존 GR00TPolicy에 버전 플래그 추가 (가장 간단)

**수정 파일**: `policies/gr00t_policy.py`만 수정

**변경 내용**:
1. `initialize()`에서 config의 `model_version` 체크
2. N1.6이면 `PolicyClient` 사용, N1.5면 `RobotInferenceClient` 사용
3. `transform_observation()`에서 버전에 따라 다른 포맷 출력
4. `get_action()`에서 N1.6 tuple 반환 처리

```
┌─────────────────────────────────────────────────────────────────┐
│  inference_allex.py (수정 없음)                                  │
│  └── GR00TPolicy.initialize(config)                             │
│       └── config['policy_config']['model_version'] = 'n16'     │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  policies/gr00t_policy.py (수정)                                 │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │  if model_version == 'n16':                                │  │
│  │      from gr00t.policy.server_client import PolicyClient  │  │
│  │      self.client = PolicyClient(...)                      │  │
│  │  else:                                                     │  │
│  │      from gr00t.eval.robot import RobotInferenceClient    │  │
│  │      self.client = RobotInferenceClient(...)              │  │
│  └───────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 Option B: 새 GR00TN16Policy 클래스 추가 (더 깔끔)

**수정 파일**:
- `policies/gr00t_n16_policy.py` (신규)
- `policies/__init__.py` (1줄)
- `inference_allex.py` (1줄 - import 추가)

```
┌─────────────────────────────────────────────────────────────────┐
│  inference_allex.py                                              │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │  if config.policy_type == 'gr00t':                        │  │
│  │      from policies import GR00TPolicy                     │  │
│  │  elif config.policy_type == 'gr00t_n16':  # ← 추가       │  │
│  │      from policies import GR00TN16Policy as GR00TPolicy   │  │
│  └───────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 3. 상세 구현

### 3.1 Option A 구현 (권장: 가장 간단)

#### 3.1.1 policies/gr00t_policy.py 수정

```python
"""
GR00T policy implementation using client-server architecture.
Supports both N1.5 and N1.6 models.
"""

from typing import Dict, Any, Optional, Literal
import numpy as np
from .base_policy import BasePolicyInterface


class WrapPolicy:
    """Wrapper for GR00T policy to add config management."""
    def __init__(self, policy, model_version: str = "n15"):
        self.policy = policy
        self._config = None
        self._model_version = model_version

    def set_config(self, config: Dict[str, Any]):
        self._config = config

    def get_action(self, observations: Dict[str, Any], config: Dict[str, Any] = None):
        if self._model_version == "n16":
            # N1.6: get_action returns (action_dict, info_dict)
            result = self.policy.get_action(observations)
            if isinstance(result, tuple):
                return result[0]  # Return only action dict
            return result
        else:
            # N1.5: get_action returns action_dict directly
            return self.policy.get_action(observations, self._config)

    def get_modality_config(self):
        return self.policy.get_modality_config()


class GR00TPolicy(BasePolicyInterface):
    """
    GR00T policy implementation supporting both N1.5 and N1.6.
    """

    def __init__(self):
        self.policy = None
        self._action_horizon = 64
        self._config = None
        self._host = None
        self._port = None
        self._model_version = "n15"  # Default to N1.5

        # Default keys
        self._camera_key_left = 'camera_ego_left'
        self._camera_key_right = 'camera_ego_right'
        self._camera_key_side = 'camera_side'
        self.data_config = None

    def initialize(self, config: Dict[str, Any]) -> None:
        """
        Initialize GR00T policy.

        Expected config:
        {
            'host': 'localhost',
            'port': 5556,
            'policy_config': {
                'model_version': 'n16',  # ← NEW: 'n15' or 'n16'
                'denoising_steps': 4,
                ...
            }
        }
        """
        self._host = config.get('host', 'localhost')
        self._port = config.get('port', 5556)

        policy_config = config.get('policy_config', {})
        self._model_version = policy_config.get('model_version', 'n15')

        print(f"🔗 Connecting to GR00T server ({self._model_version.upper()}) at {self._host}:{self._port}...")

        # ============ KEY CHANGE: Select client based on model version ============
        if self._model_version == "n16":
            from gr00t.policy.server_client import PolicyClient
            client = PolicyClient(host=self._host, port=self._port, strict=False)
        else:
            from gr00t.eval.robot import RobotInferenceClient
            client = RobotInferenceClient(host=self._host, port=self._port)
        # ==========================================================================

        self.policy = WrapPolicy(client, model_version=self._model_version)

        if policy_config:
            self.set_config(policy_config)

        print(f"✅ Connected to GR00T {self._model_version.upper()} server")

    def transform_observation(
        self,
        state: Dict[str, np.ndarray],
        torque: Optional[Dict[str, np.ndarray]],
        ego_image_left: np.ndarray,
        ego_image_right: Optional[np.ndarray],
        side_image: Optional[np.ndarray],
        task_instruction: str,
        state_history: Optional[Dict[str, np.ndarray]] = None,
        torque_history: Optional[Dict[str, np.ndarray]] = None,
        ego_image_left_history: Optional[np.ndarray] = None,
        ego_image_right_history: Optional[np.ndarray] = None,
        side_image_history: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Transform observation to appropriate format based on model version."""

        def stack_with_history(current, history):
            if history is not None:
                current_expanded = current[None, ...]
                stacked = np.concatenate([history, current_expanded], axis=0)
                return stacked[None, ...]
            else:
                return current[None, None, ...]

        # ============ KEY CHANGE: Format based on model version ============
        if self._model_version == "n16":
            return self._transform_observation_n16(
                state, torque, ego_image_left, ego_image_right, side_image,
                task_instruction, state_history, torque_history,
                ego_image_left_history, ego_image_right_history, side_image_history,
                stack_with_history
            )
        else:
            return self._transform_observation_n15(
                state, torque, ego_image_left, ego_image_right, side_image,
                task_instruction, state_history, torque_history,
                ego_image_left_history, ego_image_right_history, side_image_history,
                stack_with_history
            )
        # ===================================================================

    def _transform_observation_n15(self, state, torque, ego_image_left, ego_image_right,
                                    side_image, task_instruction, state_history, torque_history,
                                    ego_image_left_history, ego_image_right_history,
                                    side_image_history, stack_fn) -> Dict[str, Any]:
        """N1.5 flat key format."""
        obs_dict = {
            f"video.{self._camera_key_left}": stack_fn(ego_image_left, ego_image_left_history),
            'annotation.human.action.task_description': task_instruction,
        }

        for key, value in state.items():
            hist_val = state_history.get(key) if state_history else None
            obs_dict[key] = stack_fn(value, hist_val)

        if torque is not None:
            for key, value in torque.items():
                hist_val = torque_history.get(key) if torque_history else None
                obs_dict[key] = stack_fn(value, hist_val)

        if side_image is not None:
            obs_dict[f"video.{self._camera_key_side}"] = stack_fn(side_image, side_image_history)

        if ego_image_right is not None:
            obs_dict[f"video.{self._camera_key_right}"] = stack_fn(ego_image_right, ego_image_right_history)

        return obs_dict

    def _transform_observation_n16(self, state, torque, ego_image_left, ego_image_right,
                                    side_image, task_instruction, state_history, torque_history,
                                    ego_image_left_history, ego_image_right_history,
                                    side_image_history, stack_fn) -> Dict[str, Any]:
        """N1.6 nested dict format."""
        obs_dict = {
            "video": {},
            "state": {},
            "language": {"task": [[task_instruction] if isinstance(task_instruction, str)
                                   else task_instruction]},
        }

        # Video
        obs_dict["video"][self._camera_key_left] = stack_fn(ego_image_left, ego_image_left_history)
        if side_image is not None:
            obs_dict["video"][self._camera_key_side] = stack_fn(side_image, side_image_history)
        if ego_image_right is not None:
            obs_dict["video"][self._camera_key_right] = stack_fn(ego_image_right, ego_image_right_history)

        # State (strip "state." prefix)
        for key, value in state.items():
            clean_key = key.replace("state.", "")
            hist_val = state_history.get(key) if state_history else None
            obs_dict["state"][clean_key] = stack_fn(value, hist_val)

        # Torque (if present, add to state)
        if torque is not None:
            for key, value in torque.items():
                clean_key = key.replace("state.", "").replace("torque.", "")
                hist_val = torque_history.get(key) if torque_history else None
                obs_dict["state"][clean_key] = stack_fn(value, hist_val)

        return obs_dict

    def get_action(self, observation: Dict[str, Any], prev_action: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Run inference."""
        if prev_action is not None:
            observation = {**prev_action, **observation}

        action = self.policy.get_action(observation)

        # ============ KEY CHANGE: Normalize action keys for N1.6 ============
        if self._model_version == "n16":
            action = self._normalize_action_keys_n16(action)
        # ====================================================================

        return action

    def _normalize_action_keys_n16(self, action: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Convert N1.6 action keys to N1.5 format for downstream compatibility."""
        normalized = {}
        for key, value in action.items():
            # N1.6 returns: "right_arm", "left_arm", etc.
            # Downstream expects: "action.right_arm_joints", "action.left_arm_joints", etc.
            if not key.startswith("action."):
                new_key = f"action.{key}"
                if not new_key.endswith("_joints"):
                    new_key = f"{new_key}_joints"
                normalized[new_key] = value
            else:
                normalized[key] = value
        return normalized

    def convert_action_to_array(self, action_chunk: Dict[str, Any], action_dim: int) -> np.ndarray:
        """Convert action dict to numpy array."""
        # This method works for both N1.5 and N1.6 since we normalized keys
        if 'action.right_arm_joints' in action_chunk and 'action.left_arm_joints' in action_chunk:
            raw_action_chunk = np.concatenate([
                action_chunk['action.right_arm_joints'],
                action_chunk['action.left_arm_joints'],
                action_chunk['action.right_hand_joints'],
                action_chunk['action.left_hand_joints']
            ], axis=-1)

            if 'action.neck_joints' in action_chunk:
                raw_action_chunk = np.concatenate([raw_action_chunk, action_chunk['action.neck_joints']], axis=-1)
            if 'action.waist_joints' in action_chunk:
                raw_action_chunk = np.concatenate([raw_action_chunk, action_chunk['action.waist_joints']], axis=-1)

        elif 'action.right_arm_joints' in action_chunk:
            raw_action_chunk = np.concatenate([
                action_chunk['action.right_arm_joints'],
                action_chunk['action.right_hand_joints']
            ], axis=-1)

            if 'action.waist_joints' in action_chunk:
                raw_action_chunk = np.concatenate([raw_action_chunk, action_chunk['action.waist_joints']], axis=-1)
        else:
            raise ValueError(f"Unexpected action format: {list(action_chunk.keys())}")

        return raw_action_chunk.squeeze()

    # ... (나머지 메서드는 기존과 동일) ...

    def set_config(self, config: Dict[str, Any]) -> None:
        self._config = config
        if 'camera_key_left' in config:
            self._camera_key_left = config['camera_key_left']
        if 'camera_key_right' in config:
            self._camera_key_right = config['camera_key_right']
        if 'camera_key_side' in config:
            self._camera_key_side = config['camera_key_side']
        if self.policy:
            self.policy.set_config(config)

    @property
    def loading_paradigm(self) -> Literal['local', 'remote']:
        return 'remote'

    def get_action_horizon(self) -> int:
        return self._action_horizon

    def get_expected_action_dim(self, has_neck: bool, has_waist: bool, is_dual_arm: bool) -> int:
        if is_dual_arm:
            base_dim = 44
        else:
            base_dim = 22
        if has_neck:
            base_dim += 2
        if has_waist:
            base_dim += 2
        return base_dim

    def is_ready(self) -> bool:
        return self.policy is not None

    @property
    def policy_name(self) -> str:
        return "gr00t"

    @property
    def supports_stereo(self) -> bool:
        return True

    def cleanup(self) -> None:
        self.policy = None
        if self._host and self._port:
            print(f"🔌 Disconnected from GR00T server at {self._host}:{self._port}")
```

#### 3.1.2 사용법

**inference_allex.py 수정 없이 config만 변경**:

```bash
# N1.5 사용 (기존)
python inference_allex.py --policy gr00t --host gpu-server --port 5556

# N1.6 사용 (config에 model_version 추가)
python inference_allex.py --policy gr00t --host gpu-server --port 5556 \
    --policy-config '{"model_version": "n16"}'
```

또는 `modules/inference/config.py`에서 `--model-version` argument 추가:

```python
# config.py에 추가
parser.add_argument('--model-version', type=str, default='n15',
                    choices=['n15', 'n16'], help='GR00T model version')
```

---

## 4. 잠재적 문제점

### 4.0 Normalization: Server-side (수정 불필요)

**중요: 정규화는 서버에서 처리됩니다. 클라이언트에서는 정규화 로직이 필요 없습니다.**

| Version | Normalization | Denormalization |
|---------|---------------|-----------------|
| **N1.5** | `Gr00tPolicy.apply_transforms()` | `Gr00tPolicy.unapply_transforms()` |
| **N1.6** | `Gr00tN1d6Processor.__call__()` | `Gr00tN1d6Processor.decode_action()` |

**N1.5 Server**:
```python
# gr00t/model/policy.py:213-215
normalized_input = self.apply_transforms(obs_copy)       # ← Server normalizes
normalized_action = self._get_action_from_normalized_input(normalized_input)
unnormalized_action = self.unapply_transforms(...)       # ← Server denormalizes
```

**N1.6 Server**:
```python
# gr00t/policy/gr00t_policy.py:331-352
processed_inputs.append(self.processor(messages))        # ← Server normalizes
# ...
unnormalized_action = self.processor.decode_action(...)  # ← Server denormalizes
```

**클라이언트가 해야 할 것**:
1. Raw observation 전송 (정규화 X)
2. Observation 포맷 변환 (flat → nested)
3. Action key 이름 매핑

**클라이언트가 하지 않아도 되는 것**:
- State/Action 정규화
- Relative ↔ Absolute action 변환 (N1.6 server 내부 처리)

---

### 4.1 Critical: Key Mapping

| Client Key (N1.5 format) | N1.6 Server 반환 | 일치? |
|--------------------------|------------------|-------|
| `action.right_arm_joints` | `right_arm` | X → **변환 필요** |
| `action.left_arm_joints` | `left_arm` | X → **변환 필요** |
| `action.right_hand_joints` | `right_gripper` or `right_hand` | ? → **확인 필요** |

**해결**: `_normalize_action_keys_n16()` 메서드가 key를 변환

**주의**: N1.6 embodiment config에 정의된 key 이름을 확인해야 함

```python
# N1.6 modality config 확인 필요
# gr00t/configs/data/embodiment_configs.py
"action": ModalityConfig(
    modality_keys=["right_arm", "left_arm", "right_gripper", "left_gripper"],
    ...
)
```

### 4.2 Medium: RTC 미지원

| N1.5 | N1.6 | 영향 |
|------|------|------|
| `rtc_overlap_steps` | 미지원 | Action chunk 연결 불연속 가능 |
| `rtc_frozen_steps` | 미지원 | 동일 |
| `inference_cfg_scale` | 미지원 | Guidance 고정 |

**해결**: Config 무시하고 경고 출력

### 4.3 Medium: Relative Action

N1.6은 RELATIVE action을 사용할 수 있음:
- `Gr00tPolicy._get_action()`에서 `decode_action()` 호출 시 state를 전달하여 absolute로 변환
- Client 측에서는 이미 absolute action을 받음 → **문제 없음**

### 4.4 Low: Language Format

| N1.5 | N1.6 |
|------|------|
| `str` or `list[str]` | `list[list[str]]` |

**해결**: `_transform_observation_n16()`에서 변환

---

## 5. 체크리스트

### 5.1 구현 순서

1. [ ] `policies/gr00t_policy.py` 수정
   - [ ] `WrapPolicy` 수정 (N1.6 tuple 반환 처리)
   - [ ] `initialize()` 수정 (버전별 client 선택)
   - [ ] `_transform_observation_n16()` 추가
   - [ ] `_normalize_action_keys_n16()` 추가

2. [ ] 테스트
   - [ ] N1.5 server + N1.5 config → 기존대로 동작
   - [ ] N1.6 server + N1.6 config → 정상 동작

3. [ ] (선택) `modules/inference/config.py`
   - [ ] `--model-version` argument 추가

### 5.2 테스트 시나리오

```bash
# 1. N1.5 테스트 (기존 동작 확인)
# Server (gr00t repo)
python scripts/inference_service.py --server --model-path nvidia/GR00T-N1.5-3B

# Client
python inference_allex.py --policy gr00t --port 7777

# 2. N1.6 테스트
# Server (Isaac-GR00T repo)
python -m gr00t.eval.run_gr00t_server --model-path nvidia/GR00T-N1.6-3B --port 5555

# Client (model_version 추가)
python inference_allex.py --policy gr00t --port 5555 --model-version n16
```

### 5.3 Key Mapping 확인 사항

N1.6 server가 반환하는 정확한 action key 이름 확인:

```python
# N1.6 server에서 테스트
from gr00t.policy.server_client import PolicyClient
client = PolicyClient(host="localhost", port=5555)

# Dummy observation으로 테스트
obs = {...}
action, info = client.get_action(obs)
print("Action keys:", action.keys())
# 예상: ['right_arm', 'left_arm', 'right_gripper', 'left_gripper'] 등
```

---

## 6. 요약

### 6.1 최소 수정 접근법

| 파일 | 수정량 | 변경 내용 |
|------|--------|-----------|
| `policies/gr00t_policy.py` | ~80줄 | N1.6 client, observation format, action key 변환 |
| `inference_allex.py` | 0줄 | 수정 없음 (config로 제어) |
| `modules/inference/config.py` | ~3줄 | (선택) `--model-version` 추가 |

### 6.2 핵심 변경점

1. **Client 선택**: `PolicyClient` (N1.6) vs `RobotInferenceClient` (N1.5)
2. **Observation 포맷**: Flat keys (N1.5) vs Nested dict (N1.6)
3. **Action key 변환**: `right_arm` → `action.right_arm_joints`
4. **반환 타입 처리**: `dict` (N1.5) vs `tuple(dict, dict)` (N1.6)

### 6.3 수정 불필요 항목

- **정규화 (Normalization)**: 서버에서 처리 → 클라이언트 수정 불필요
- **Relative → Absolute 변환**: 서버에서 처리 → 클라이언트 수정 불필요
- **Statistics 로딩**: 서버에서 처리 → 클라이언트 수정 불필요

### 6.4 제한사항

- RTC config (`rtc_overlap_steps`, `rtc_frozen_steps`) 미지원
- CFG scale 동적 변경 미지원
- Embodiment별 key mapping 확인 필요
