# ALLEX Robot GR00T N1.6 Inference Manual

이 문서는 ALLEX 휴머노이드 로봇을 위한 GR00T N1.6 inference 설정 및 실행 방법을 설명합니다.

## Overview

GR00T N1.6은 server-client 아키텍처를 사용합니다:
- **Server**: GPU에서 모델 추론 실행 (gr00t-n16 환경)
- **Client**: 로봇/환경에서 observation을 서버로 전송하고 action을 수신 (gr00t-n16 환경 + real-allex-test)

## ALLEX Robot Specifications

| Component | Details |
|-----------|---------|
| **Total DOF** | 48 |
| Right arm | 7 joints |
| Left arm | 7 joints |
| Right hand | 15 joints |
| Left hand | 15 joints |
| Neck | 2 joints |
| Waist | 2 joints |
| **Cameras** | 2 (camera_ego_left, camera_ego_right) |
| **Action horizon** | 40 steps |
| **Image size** | 224x224 |

## Environment Setup

### Prerequisites

- Python 3.10
- ROS2 Humble
- CUDA (for GPU inference)
- uv package manager

### 1. gr00t-n16 Repository Setup

```bash
cd <GR00T_N16_DIR>

# Install uv if not available
curl -LsSf https://astral.sh/uv/install.sh | sh

# Sync environment
uv sync --python 3.10

# Add client dependencies (if running client from this env)
uv add loop-rate-limiters mujoco pyautogui pyqt5 cvxpy pinocchio yourdfpy mink ipython
uv add pyserial numba h5py zarr pynput rerun-sdk deepdiff gdown flask draccus jsonlines imageio imageio-ffmpeg opencv-python

# Verify installation
uv run python -c "from gr00t.policy.server_client import PolicyServer, PolicyClient; print('OK')"
```

### 2. Client Environment Setup

클라이언트는 gr00t-n16 환경에서 실행하되, real-allex-test의 코드를 사용합니다.

**필수 환경 변수:**

```bash
# ROS2 환경 (live 모드에서 필요)
source /opt/ros/humble/setup.bash

# Display 설정 (MuJoCo 시각화용)
export DISPLAY=:1

# Python path 설정
export PYTHONPATH="<REAL_ALLEX_DIR>:<REAL_ALLEX_DIR>/utility:<REAL_ALLEX_DIR>/vendor/lerobot_research:$PYTHONPATH"
```

**환경 변수 설명:**
| 변수 | 설명 |
|------|------|
| `DISPLAY` | X11 디스플레이 (MuJoCo viewer용) |
| `PYTHONPATH` | real-allex-test, utility, lerobot_research 경로 포함 |

## Server-Side Operations

### Model Inference Server

```bash
cd <GR00T_N16_DIR>

uv run python gr00t/eval/run_gr00t_server.py \
    --model-path <CHECKPOINT_PATH> \
    --embodiment-tag NEW_EMBODIMENT \
    --device cuda:0 \
    --host 0.0.0.0 \
    --port <PORT>
```

**Server Parameters:**
| Parameter | Description | Example |
|-----------|-------------|---------|
| `--model-path` | 체크포인트 경로 | `/path/to/checkpoint` |
| `--embodiment-tag` | 로봇 타입 | `NEW_EMBODIMENT` |
| `--device` | GPU 디바이스 | `cuda:0` |
| `--host` | 바인딩 주소 | `0.0.0.0` (외부 접속 허용) |
| `--port` | 서버 포트 | `5555` |

**Performance** (RTX 4090):
- Model load time: ~90초
- First inference: ~360ms (warmup 포함)
- Subsequent inference: ~80ms

## Client-Side Operations

### Running inference_allex.py

gr00t-n16 디렉토리에서 실행:

```bash
cd <GR00T_N16_DIR>

# 환경 설정
source /opt/ros/humble/setup.bash
export DISPLAY=:1
export PYTHONPATH="<REAL_ALLEX_DIR>:<REAL_ALLEX_DIR>/utility:<REAL_ALLEX_DIR>/vendor/lerobot_research:$PYTHONPATH"

# 클라이언트 실행
uv run python <REAL_ALLEX_DIR>/inference_allex.py \
    --policy gr00t_n16 \
    --host <SERVER_HOST> \
    --port <SERVER_PORT> \
    --source <SOURCE_MODE> \
    [OPTIONS]
```

### Client Parameters

**Required Parameters:**
| Parameter | Description | Values |
|-----------|-------------|--------|
| `--policy` | 정책 타입 | `gr00t_n16` |
| `--host` | 서버 호스트 | `localhost`, IP 주소 |
| `--port` | 서버 포트 | `5555` |
| `--source` | 데이터 소스 | `replay`, `live` |

**Optional Parameters:**
| Parameter | Description | Default |
|-----------|-------------|---------|
| `--dataset-path` | 데이터셋 경로 (replay 모드) | - |
| `--stereo` | 스테레오 카메라 사용 | False |
| `--task` | 태스크 instruction | - |
| `--rtc` | Real-Time Control 모드 | False |
| `--debug` | 디버그 로깅 | False |

### Usage Examples

**Replay Mode** (데이터셋에서 observation 읽기):
```bash
uv run python <REAL_ALLEX_DIR>/inference_allex.py \
    --policy gr00t_n16 \
    --host localhost \
    --port 5555 \
    --source replay \
    --dataset-path <DATASET_PATH> \
    --stereo
```

**Live Mode** (실제 로봇):
```bash
uv run python <REAL_ALLEX_DIR>/inference_allex.py \
    --policy gr00t_n16 \
    --host localhost \
    --port 5555 \
    --source live \
    --stereo
```

**Custom Task Instruction:**
```bash
uv run python <REAL_ALLEX_DIR>/inference_allex.py \
    --policy gr00t_n16 \
    --host localhost \
    --port 5555 \
    --source live \
    --task "pick the blue cube with left hand"
```

## Data Format

### Observation Format (Client → Server)

```python
observation = {
    "video": {
        "camera_ego_left": np.ndarray,   # (B, T, H, W, 3), uint8
        "camera_ego_right": np.ndarray,  # (B, T, H, W, 3), uint8
    },
    "state": {
        "right_arm_joints": np.ndarray,  # (B, T, 7), float32
        "left_arm_joints": np.ndarray,   # (B, T, 7), float32
        "right_hand_joints": np.ndarray, # (B, T, 15), float32
        "left_hand_joints": np.ndarray,  # (B, T, 15), float32
        "neck_joints": np.ndarray,       # (B, T, 2), float32
        "waist_joints": np.ndarray,      # (B, T, 2), float32
    },
    "language": {
        "annotation.human.task_description": ["task instruction"],  # [str] (batch of strings)
    },
}
```

### Action Format (Server → Client)

```python
action = {
    "right_arm_joints": np.ndarray,  # (B, 40, 7), float32
    "left_arm_joints": np.ndarray,   # (B, 40, 7), float32
    "right_hand_joints": np.ndarray, # (B, 40, 15), float32
    "left_hand_joints": np.ndarray,  # (B, 40, 15), float32
    "neck_joints": np.ndarray,       # (B, 40, 2), float32
    "waist_joints": np.ndarray,      # (B, 40, 2), float32
}
# Total: 48 DOF x 40 timesteps
```

## Direct PolicyClient Usage

```python
import numpy as np
from gr00t.policy.server_client import PolicyClient

# Connect to server
client = PolicyClient(host='localhost', port=5555, strict=False)

# Check connection
assert client.ping(), "Server not responding!"

# Get modality config from server
config = client.get_modality_config()
print(f"Video keys: {config['video'].modality_keys}")
print(f"State keys: {config['state'].modality_keys}")
print(f"Action horizon: {len(config['action'].delta_indices)}")

# Create observation
obs = {
    'video': {
        'camera_ego_left': np.zeros((1, 1, 224, 224, 3), dtype=np.uint8),
        'camera_ego_right': np.zeros((1, 1, 224, 224, 3), dtype=np.uint8),
    },
    'state': {
        'right_arm_joints': np.zeros((1, 1, 7), dtype=np.float32),
        'left_arm_joints': np.zeros((1, 1, 7), dtype=np.float32),
        'right_hand_joints': np.zeros((1, 1, 15), dtype=np.float32),
        'left_hand_joints': np.zeros((1, 1, 15), dtype=np.float32),
        'neck_joints': np.zeros((1, 1, 2), dtype=np.float32),
        'waist_joints': np.zeros((1, 1, 2), dtype=np.float32),
    },
    'language': {
        'annotation.human.task_description': ['pick the blue cube'],  # [str]
    },
}

# Get action
action, info = client.get_action(obs)

# Action shapes: (B, T, D) where T=40 (action horizon)
for key, value in action.items():
    print(f"{key}: {value.shape}")
```

## Troubleshooting

### Port Already in Use

```bash
# Find process using port
lsof -i :<PORT>

# Kill process
kill <PID>
```

### Connection Timeout

1. 서버가 실행 중인지 확인: `lsof -i :<PORT>`
2. 방화벽 설정 확인
3. `--host 0.0.0.0` 사용 (외부 접속 허용)

### Module Not Found Errors

PYTHONPATH가 올바르게 설정되었는지 확인:
```bash
echo $PYTHONPATH
# 다음 경로들이 포함되어야 함:
# - <REAL_ALLEX_DIR>
# - <REAL_ALLEX_DIR>/utility
# - <REAL_ALLEX_DIR>/vendor/lerobot_research
```

### Tensor Serialization Error

observation에 torch.Tensor가 포함된 경우 발생. `gr00t_n16_policy.py`가 자동으로 numpy로 변환합니다.

### DISPLAY Environment Variable

headless 환경에서 client 실행 시:
```bash
export DISPLAY=:1
# 또는
DISPLAY=:1 uv run python ...
```

## Quick Reference

### Minimal Server Start
```bash
cd <GR00T_N16_DIR>
uv run python gr00t/eval/run_gr00t_server.py \
    --model-path <CKPT> \
    --embodiment-tag NEW_EMBODIMENT \
    --device cuda:0 \
    --host 0.0.0.0 \
    --port 5555
```

### Minimal Client Start
```bash
cd <GR00T_N16_DIR>
source /opt/ros/humble/setup.bash
export DISPLAY=:1
export PYTHONPATH="<REAL_ALLEX>:<REAL_ALLEX>/utility:<REAL_ALLEX>/vendor/lerobot_research:$PYTHONPATH"

uv run python <REAL_ALLEX>/inference_allex.py \
    --policy gr00t_n16 \
    --host localhost \
    --port 5555 \
    --source replay \
    --dataset-path <DATASET> \
    --stereo
```
