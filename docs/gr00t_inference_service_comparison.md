# GR00T N1.5 vs N1.6 Inference Service 비교 분석

이 문서는 GR00T N1.5와 N1.6의 네트워크 기반 inference service (ZMQ/HTTP server-client)를 비교 분석합니다.

## 목차

1. [요약: N1.6에서 유사 기능 지원 여부](#1-요약-n16에서-유사-기능-지원-여부)
2. [아키텍처 비교](#2-아키텍처-비교)
3. [N1.5 Inference Service 상세](#3-n15-inference-service-상세)
4. [N1.6 Inference Service 상세](#4-n16-inference-service-상세)
5. [주요 차이점](#5-주요-차이점)
6. [사용법 비교](#6-사용법-비교)
7. [Inference Pipeline 흐름 비교](#7-inference-pipeline-흐름-비교)

---

## 1. 요약: N1.6에서 유사 기능 지원 여부

| 기능 | N1.5 | N1.6 | 비고 |
|------|------|------|------|
| **ZMQ Server** | O | O | 핵심 기능 지원 |
| **HTTP Server** | O (FastAPI) | X | N1.6에서는 미지원 |
| **PolicyClient** | O | O | 네트워크 클라이언트 |
| **Video Encoding** | O | X | 대역폭 절감용 JPEG 압축 |
| **API Token 인증** | O | O | 보안 인증 |
| **torch.compile** | O | X | 모델 컴파일 최적화 |
| **Replay Policy** | X | O | 데이터셋 재생 정책 |
| **Sim Policy Wrapper** | X | O | 시뮬레이션 환경 호환 |

**결론**: N1.6은 ZMQ 기반 inference service를 지원하지만, HTTP server 및 video encoding 기능은 제외되었습니다.

---

## 2. 아키텍처 비교

### 2.1 파일 구조 비교

| 컴포넌트 | N1.5 | N1.6 |
|----------|------|------|
| **Entry Script** | `scripts/inference_service.py` | `gr00t/eval/run_gr00t_server.py` |
| **Server/Client** | `gr00t/eval/service.py` (Base) | `gr00t/policy/server_client.py` |
| | `gr00t/eval/robot.py` (Robot) | |
| **HTTP Service** | `gr00t/eval/http_service.py` | 없음 |
| **Policy** | `gr00t/model/policy.py` | `gr00t/policy/gr00t_policy.py` |

### 2.2 클래스 계층 비교

**N1.5:**
```
BaseInferenceServer
    └── RobotInferenceServer

BaseInferenceClient
    └── RobotInferenceClient
    └── ExternalRobotInferenceClient

BasePolicy
    └── Gr00tPolicy

HTTPInferenceServer (독립)
HttpClientPolicy (독립)
```

**N1.6:**
```
PolicyServer (독립)
PolicyClient ← BasePolicy
    └── (implements get_action via RPC)

BasePolicy
    └── Gr00tPolicy
    └── ReplayPolicy
    └── Gr00tSimPolicyWrapper
```

---

## 3. N1.5 Inference Service 상세

### 3.1 Entry Point (scripts/inference_service.py)

```python
@dataclass
class ArgsConfig:
    model_path: str = "nvidia/GR00T-N1.5-3B"
    embodiment_tag: str = "gr1"
    data_config: str = "fourier_gr1_arms_waist"
    port: int = 7777
    host: str = "0.0.0.0"
    server: bool = False
    client: bool = False
    denoising_steps: int = 4
    api_token: str = None
    http_server: bool = False          # HTTP 서버 옵션
    encode_video: bool = False         # 비디오 인코딩 옵션
    compile: bool = False              # torch.compile 옵션
```

### 3.2 Server 초기화 (N1.5)

```python
# 1. Data config 로드
data_config = load_data_config(args.data_config)
modality_config = data_config.modality_config()
modality_transform = data_config.transform()

# 2. Policy 생성
policy = Gr00tPolicy(
    model_path=args.model_path,
    modality_config=modality_config,
    modality_transform=modality_transform,
    embodiment_tag=args.embodiment_tag,
    denoising_steps=args.denoising_steps,
)

# 3. 선택적 torch.compile
if args.compile:
    policy.model.action_head.model.forward = torch.compile(
        policy.model.action_head.model.forward, mode="max-autotune"
    )

# 4. 서버 시작
if args.http_server:
    server = HTTPInferenceServer(policy, port, host, api_token)
else:
    server = RobotInferenceServer(policy, port, api_token)
server.run()
```

### 3.3 BaseInferenceServer (gr00t/eval/service.py)

```python
class BaseInferenceServer:
    def __init__(self, host: str = "*", port: int = 5555, api_token: str = None):
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REP)
        self.socket.bind(f"tcp://{host}:{port}")
        self._endpoints: dict[str, EndpointHandler] = {}

        # 기본 엔드포인트 등록
        self.register_endpoint("ping", self._handle_ping, requires_input=False)
        self.register_endpoint("kill", self._kill_server, requires_input=False)

    def register_endpoint(
        self,
        name: str,
        handler: Callable,
        requires_input: bool = True,
        arg_names: list[str] = None,      # N1.5 고유: 명시적 인자 지정
        default_args: dict = None,         # N1.5 고유: 기본값 지정
    ):
        self._endpoints[name] = EndpointHandler(handler, requires_input, arg_names, default_args)

    def run(self):
        while self.running:
            message = self.socket.recv()
            request = MsgSerializer.from_bytes(message)

            # API 토큰 검증
            if not self._validate_token(request):
                self.socket.send(MsgSerializer.to_bytes({"error": "Unauthorized"}))
                continue

            endpoint = request.get("endpoint", "get_action")
            handler = self._endpoints[endpoint]

            # 명시적 인자 추출 또는 단일 dict 전달
            if handler.arg_names is not None:
                args = [request_data[name] for name in handler.arg_names]
                result = handler.handler(*args)
            else:
                result = handler.handler(request_data)

            self.socket.send(MsgSerializer.to_bytes(result))
```

### 3.4 RobotInferenceServer (gr00t/eval/robot.py)

```python
class RobotInferenceServer(BaseInferenceServer):
    def __init__(self, model, host="*", port=5555, api_token=None, encode_video=False):
        super().__init__(host, port, api_token)
        self.encode_video = encode_video
        self.model = model

        # 엔드포인트 등록
        self.register_endpoint(
            "get_action",
            self._get_action,
            arg_names=["observations", "config"]  # 명시적 인자
        )
        self.register_endpoint("get_modality_config", model.get_modality_config, requires_input=False)

    def _get_action(self, observations: dict, config: dict) -> dict:
        if self.encode_video:
            observations = self._decode_video(observations)
        return self.model.get_action(observations, config)

    def _decode_video(self, observation: dict) -> dict:
        """JPEG 인코딩된 프레임을 디코딩"""
        for key, value in observation.items():
            if "video" in key:
                frames = [cv2.imdecode(np.frombuffer(frame, np.uint8), cv2.IMREAD_COLOR)
                          for frame in value if isinstance(frame, bytes)]
                observation[key] = np.array(frames)
        return observation
```

### 3.5 HTTP Server (gr00t/eval/http_service.py)

```python
class HTTPInferenceServer:
    def __init__(self, policy, port, host="0.0.0.0", api_token=None):
        self.policy = policy
        self.app = FastAPI(title="GR00T Inference Server")
        self.app.post("/act")(self.predict_action)
        self.app.get("/health")(self.health_check)

    def predict_action(self, payload: Dict[str, Any]) -> JSONResponse:
        obs = payload["observation"]
        config = payload.get("config")
        action = self.policy.get_action(obs, config)
        return JSONResponse(content=action)

    def run(self):
        uvicorn.run(self.app, host=self.host, port=self.port)

class HttpClientPolicy(BasePolicy):
    def get_action(self, observation, config=None):
        response = requests.post(
            f"http://{self.host}:{self.port}/act",
            json={"observation": observation, "config": config},
        )
        return response.json()
```

### 3.6 N1.5 Gr00tPolicy.get_action 흐름

```python
# gr00t/model/policy.py:150-219
def get_action(self, observations, config=None):
    obs_copy = observations.copy()

    # 1. 배치 확인 및 unsqueeze
    is_batch = self._check_state_is_batched(obs_copy)
    if not is_batch:
        obs_copy = unsqueeze_dict_values(obs_copy)

    # 2. numpy 변환
    for k, v in obs_copy.items():
        if not isinstance(v, np.ndarray):
            obs_copy[k] = np.array(v)

    # 3. Inference config 설정
    if config is not None:
        self.model.action_head.num_inference_timesteps = config.get("denoising_steps", 16)
        self.model.action_head.config.inference_rtc_overlap_steps = config.get("rtc_overlap_steps")
        self.model.action_head.config.inference_rtc_frozen_steps = config.get("rtc_frozen_steps")
        self.model.action_head.config.inference_cfg_scale = config.get("inference_cfg_scale", 1.0)

    # 4. Transform 적용 (정규화)
    normalized_input = self.apply_transforms(obs_copy)

    # 5. 모델 추론
    normalized_action = self._get_action_from_normalized_input(normalized_input)

    # 6. Transform 역적용 (역정규화)
    unnormalized_action = self.unapply_transforms({"action": normalized_action.cpu()})

    # 7. squeeze
    if not is_batch:
        unnormalized_action = squeeze_dict_values(unnormalized_action)

    return unnormalized_action
```

---

## 4. N1.6 Inference Service 상세

### 4.1 Entry Point (gr00t/eval/run_gr00t_server.py)

```python
@dataclass
class ServerConfig:
    # Gr00t policy configs
    model_path: str | None = None
    embodiment_tag: EmbodimentTag = EmbodimentTag.NEW_EMBODIMENT
    device: str = "cuda"

    # Replay policy configs
    dataset_path: str | None = None
    modality_config_path: str | None = None
    execution_horizon: int | None = None

    # Server configs
    host: str = "127.0.0.1"
    port: int = 5555
    strict: bool = True
    use_sim_policy_wrapper: bool = False
```

### 4.2 Server 초기화 (N1.6)

```python
def main(config: ServerConfig):
    # 1. Policy 생성 (model_path 또는 dataset_path 기반)
    if config.model_path is not None:
        policy = Gr00tPolicy(
            embodiment_tag=config.embodiment_tag,
            model_path=config.model_path,
            device=config.device,
            strict=config.strict,
        )
    elif config.dataset_path is not None:
        # ReplayPolicy: 데이터셋에서 action 재생
        policy = ReplayPolicy(
            dataset_path=config.dataset_path,
            modality_configs=modality_configs,
            execution_horizon=config.execution_horizon,
            strict=config.strict,
        )

    # 2. 선택적 Sim Policy Wrapper
    if config.use_sim_policy_wrapper:
        policy = Gr00tSimPolicyWrapper(policy)

    # 3. 서버 시작 (ZMQ only)
    server = PolicyServer(policy=policy, host=config.host, port=config.port)
    server.run()
```

### 4.3 PolicyServer (gr00t/policy/server_client.py)

```python
class PolicyServer:
    def __init__(self, policy: BasePolicy, host: str = "*", port: int = 5555, api_token: str = None):
        self.policy = policy
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REP)
        self.socket.bind(f"tcp://{host}:{port}")
        self._endpoints: dict[str, EndpointHandler] = {}

        # 기본 엔드포인트 등록
        self.register_endpoint("ping", self._handle_ping, requires_input=False)
        self.register_endpoint("kill", self._kill_server, requires_input=False)
        self.register_endpoint("get_action", self.policy.get_action)
        self.register_endpoint("reset", self.policy.reset)
        self.register_endpoint("get_modality_config",
                               getattr(self.policy, "get_modality_config", lambda: {}),
                               requires_input=False)

    def register_endpoint(self, name: str, handler: Callable, requires_input: bool = True):
        # N1.6: arg_names, default_args 없음 (단순화)
        self._endpoints[name] = EndpointHandler(handler, requires_input)

    def run(self):
        while self.running:
            message = self.socket.recv()
            request = MsgSerializer.from_bytes(message)

            if not self._validate_token(request):
                self.socket.send(MsgSerializer.to_bytes({"error": "Unauthorized"}))
                continue

            endpoint = request.get("endpoint", "get_action")
            handler = self._endpoints[endpoint]

            # N1.6: 항상 **kwargs로 전달
            result = (
                handler.handler(**request.get("data", {}))
                if handler.requires_input
                else handler.handler()
            )
            self.socket.send(MsgSerializer.to_bytes(result))
```

### 4.4 PolicyClient (gr00t/policy/server_client.py)

```python
class PolicyClient(BasePolicy):
    """ZMQ 클라이언트로 원격 Policy 호출"""

    def __init__(self, host="localhost", port=5555, timeout_ms=15000, api_token=None, strict=False):
        super().__init__(strict=strict)
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REQ)
        self.socket.connect(f"tcp://{self.host}:{self.port}")

    def call_endpoint(self, endpoint: str, data: dict | None = None, requires_input: bool = True):
        request = {"endpoint": endpoint}
        if requires_input:
            request["data"] = data
        if self.api_token:
            request["api_token"] = self.api_token

        self.socket.send(MsgSerializer.to_bytes(request))
        response = MsgSerializer.from_bytes(self.socket.recv())

        if isinstance(response, dict) and "error" in response:
            raise RuntimeError(f"Server error: {response['error']}")
        return response

    def _get_action(self, observation, options=None):
        response = self.call_endpoint(
            "get_action", {"observation": observation, "options": options}
        )
        return tuple(response)  # (action, info)

    def reset(self, options=None):
        return self.call_endpoint("reset", {"options": options})

    def get_modality_config(self):
        return self.call_endpoint("get_modality_config", requires_input=False)
```

### 4.5 N1.6 Gr00tPolicy._get_action 흐름

```python
# gr00t/policy/gr00t_policy.py:306-358
def _get_action(self, observation, options=None):
    # 1. 배치 분리
    unbatched_observations = self._unbatch_observation(observation)

    # 2. 각 observation을 VLAStepData로 변환 및 처리
    processed_inputs = []
    states = []
    for obs in unbatched_observations:
        vla_step_data = self._to_vla_step_data(obs)
        states.append(vla_step_data.states)
        messages = [{"type": MessageType.EPISODE_STEP.value, "content": vla_step_data}]
        processed_inputs.append(self.processor(messages))  # Gr00tN1d6Processor

    # 3. Collation
    collated_inputs = self.collate_fn(processed_inputs)
    collated_inputs = _rec_to_dtype(collated_inputs, dtype=torch.bfloat16)

    # 4. 모델 추론
    with torch.inference_mode():
        model_pred = self.model.get_action(**collated_inputs)
    normalized_action = model_pred["action_pred"].float()

    # 5. Action 디코딩 (역정규화 + relative→absolute)
    batched_states = {k: np.stack([s[k] for s in states], axis=0)
                      for k in self.modality_configs["state"].modality_keys}
    unnormalized_action = self.processor.decode_action(
        normalized_action.cpu().numpy(), self.embodiment_tag, batched_states
    )

    return {k: v.astype(np.float32) for k, v in unnormalized_action.items()}, {}
```

---

## 5. 주요 차이점

### 5.1 기능 차이

| 기능 | N1.5 | N1.6 |
|------|------|------|
| **HTTP Server** | FastAPI + uvicorn | 미지원 |
| **Video Encoding** | JPEG 압축/해제 | 미지원 |
| **torch.compile** | 지원 (warm-up 포함) | 미지원 |
| **Inference Config** | 동적 denoising_steps, RTC, CFG scale | 미지원 (고정) |
| **Data Config** | `load_data_config()` | modality_config 직접 지정 |
| **ReplayPolicy** | 미지원 | 지원 (데이터셋 재생) |
| **SimPolicyWrapper** | 미지원 | 지원 |
| **Strict Mode** | 미지원 | 지원 |

### 5.2 아키텍처 차이

| 항목 | N1.5 | N1.6 |
|------|------|------|
| **Server 클래스** | `BaseInferenceServer` → `RobotInferenceServer` | `PolicyServer` (단일) |
| **Endpoint 등록** | `arg_names`, `default_args` 지원 | `requires_input`만 지원 |
| **Policy.get_action** | `observations, config` 인자 | `observation, options` 인자 |
| **Transform** | `ComposedModalityTransform` | `Gr00tN1d6Processor` |
| **Action 반환** | `Dict[str, np.ndarray]` | `Tuple[Dict, Dict]` (action, info) |

### 5.3 Observation 형식 차이

**N1.5:**
```python
obs = {
    "video.ego_view": np.ndarray,        # (T, H, W, C) or (B, T, H, W, C)
    "state.left_arm": np.ndarray,        # (T, D) or (B, T, D)
    "state.right_arm": np.ndarray,
    "annotation.human.action.task_description": ["task instruction"],
}
```

**N1.6:**
```python
observation = {
    "video": {
        "ego_view": np.ndarray,          # (B, T, H, W, C)
    },
    "state": {
        "left_arm": np.ndarray,          # (B, T, D)
        "right_arm": np.ndarray,
    },
    "language": {
        "task": [["task instruction"]],  # (B, T) nested list
    },
}
```

### 5.4 Serialization 차이

**N1.5 MsgSerializer:**
```python
# ModalityConfig 직렬화
if isinstance(obj, ModalityConfig):
    return {"__ModalityConfig_class__": True, "as_json": obj.model_dump_json()}

# 역직렬화
if "__ModalityConfig_class__" in obj:
    return ModalityConfig(**json.loads(obj["as_json"]))
```

**N1.6 MsgSerializer:**
```python
# ModalityConfig 직렬화
if isinstance(obj, ModalityConfig):
    return {"__ModalityConfig_class__": True, "as_json": to_json_serializable(obj)}

# 역직렬화
if "__ModalityConfig_class__" in obj:
    return ModalityConfig(**obj["as_json"])
```

---

## 6. 사용법 비교

### 6.1 N1.5 Server 실행

```bash
# ZMQ Server (기본)
python scripts/inference_service.py --server \
    --model-path nvidia/GR00T-N1.5-3B \
    --embodiment-tag gr1 \
    --data-config fourier_gr1_arms_waist \
    --port 7777 \
    --denoising-steps 4

# HTTP Server
python scripts/inference_service.py --server --http-server \
    --model-path nvidia/GR00T-N1.5-3B \
    --port 8000

# torch.compile 활성화
python scripts/inference_service.py --server --compile \
    --model-path nvidia/GR00T-N1.5-3B

# Client 테스트
python scripts/inference_service.py --client --port 7777
python scripts/inference_service.py --client --http-server --port 8000
```

### 6.2 N1.6 Server 실행

```bash
# ZMQ Server
python -m gr00t.eval.run_gr00t_server \
    --model-path nvidia/GR00T-N1.6-3B \
    --embodiment-tag NEW_EMBODIMENT \
    --device cuda \
    --port 5555 \
    --host 127.0.0.1

# Sim Policy Wrapper 사용
python -m gr00t.eval.run_gr00t_server \
    --model-path nvidia/GR00T-N1.6-3B \
    --use-sim-policy-wrapper

# ReplayPolicy (데이터셋 재생)
python -m gr00t.eval.run_gr00t_server \
    --dataset-path /path/to/dataset \
    --embodiment-tag GR1 \
    --execution-horizon 16
```

### 6.3 N1.6 Client 코드

```python
from gr00t.policy.server_client import PolicyClient

# 클라이언트 생성
client = PolicyClient(host="localhost", port=5555, strict=False)

# Ping 테스트
if client.ping():
    print("Server is running")

# Modality config 조회
modality_config = client.get_modality_config()

# Action 요청
observation = {
    "video": {"ego_view": np.random.randint(0, 256, (1, 1, 256, 256, 3), dtype=np.uint8)},
    "state": {"left_arm": np.random.rand(1, 1, 7).astype(np.float32)},
    "language": {"task": [["pick up the object"]]},
}
action, info = client.get_action(observation)

# 서버 종료
client.kill_server()
```

---

## 7. Inference Pipeline 흐름 비교

### 7.1 N1.5 Pipeline

```
┌───────────────────────────────────────────────────────────────────────────────┐
│  Client                                                                        │
│  ┌─────────────────────────────────────────────────────────────────────────┐  │
│  │  obs = {                                                                 │  │
│  │      "video.ego_view": (T, H, W, C),                                    │  │
│  │      "state.left_arm": (T, D),                                          │  │
│  │      "annotation.human.action.task_description": ["task"],              │  │
│  │  }                                                                       │  │
│  └─────────────────────────────────────────────────────────────────────────┘  │
│                                    │                                           │
│                    ┌───────────────┴───────────────┐                          │
│                    │  ZMQ/HTTP 전송                 │                          │
│                    │  (선택적 JPEG 압축)            │                          │
│                    └───────────────┬───────────────┘                          │
└────────────────────────────────────┼──────────────────────────────────────────┘
                                     │
┌────────────────────────────────────┼──────────────────────────────────────────┐
│  Server (RobotInferenceServer / HTTPInferenceServer)                          │
│                                    ▼                                           │
│  ┌─────────────────────────────────────────────────────────────────────────┐  │
│  │  1. 선택적 JPEG 디코딩                                                   │  │
│  └─────────────────────────────────────────────────────────────────────────┘  │
│                                    │                                           │
│                                    ▼                                           │
│  ┌─────────────────────────────────────────────────────────────────────────┐  │
│  │  2. Gr00tPolicy.get_action(obs, config)                                 │  │
│  │     a) unsqueeze (배치 차원 추가)                                        │  │
│  │     b) config 적용 (denoising_steps, RTC, CFG)                          │  │
│  │     c) modality_transform.apply() → 정규화                              │  │
│  │     d) model.get_action() → 모델 추론                                   │  │
│  │     e) modality_transform.unapply() → 역정규화                          │  │
│  │     f) squeeze (배치 차원 제거)                                          │  │
│  └─────────────────────────────────────────────────────────────────────────┘  │
│                                    │                                           │
│                                    ▼                                           │
│  ┌─────────────────────────────────────────────────────────────────────────┐  │
│  │  Output: {"action.left_arm": (horizon, D), ...}                         │  │
│  └─────────────────────────────────────────────────────────────────────────┘  │
└───────────────────────────────────────────────────────────────────────────────┘
```

### 7.2 N1.6 Pipeline

```
┌───────────────────────────────────────────────────────────────────────────────┐
│  Client                                                                        │
│  ┌─────────────────────────────────────────────────────────────────────────┐  │
│  │  observation = {                                                         │  │
│  │      "video": {"ego_view": (B, T, H, W, C)},                            │  │
│  │      "state": {"left_arm": (B, T, D)},                                  │  │
│  │      "language": {"task": [["task"]]},                                  │  │
│  │  }                                                                       │  │
│  └─────────────────────────────────────────────────────────────────────────┘  │
│                                    │                                           │
│                    ┌───────────────┴───────────────┐                          │
│                    │  ZMQ 전송 (msgpack + numpy)    │                          │
│                    └───────────────┬───────────────┘                          │
└────────────────────────────────────┼──────────────────────────────────────────┘
                                     │
┌────────────────────────────────────┼──────────────────────────────────────────┐
│  Server (PolicyServer)                                                         │
│                                    ▼                                           │
│  ┌─────────────────────────────────────────────────────────────────────────┐  │
│  │  1. Gr00tPolicy._get_action(observation, options)                       │  │
│  └─────────────────────────────────────────────────────────────────────────┘  │
│                                    │                                           │
│                                    ▼                                           │
│  ┌─────────────────────────────────────────────────────────────────────────┐  │
│  │  2. _unbatch_observation() → 배치 분리                                   │  │
│  └─────────────────────────────────────────────────────────────────────────┘  │
│                                    │                                           │
│                                    ▼                                           │
│  ┌─────────────────────────────────────────────────────────────────────────┐  │
│  │  3. For each obs:                                                        │  │
│  │     a) _to_vla_step_data() → VLAStepData 변환                           │  │
│  │     b) Gr00tN1d6Processor(messages)                                     │  │
│  │        - state_action_processor.apply() → 정규화 + absolute→relative    │  │
│  │        - Image transform                                                 │  │
│  │        - VLM tokenization                                                │  │
│  └─────────────────────────────────────────────────────────────────────────┘  │
│                                    │                                           │
│                                    ▼                                           │
│  ┌─────────────────────────────────────────────────────────────────────────┐  │
│  │  4. collate_fn() → 배치 생성                                             │  │
│  └─────────────────────────────────────────────────────────────────────────┘  │
│                                    │                                           │
│                                    ▼                                           │
│  ┌─────────────────────────────────────────────────────────────────────────┐  │
│  │  5. model.get_action() → 모델 추론 (DiT)                                │  │
│  │     Output: normalized RELATIVE action (B, T, D)                        │  │
│  └─────────────────────────────────────────────────────────────────────────┘  │
│                                    │                                           │
│                                    ▼                                           │
│  ┌─────────────────────────────────────────────────────────────────────────┐  │
│  │  6. processor.decode_action()                                            │  │
│  │     a) Split by joint group                                              │  │
│  │     b) state_action_processor.unapply_action()                          │  │
│  │        - Unnormalize (역정규화)                                          │  │
│  │        - relative → absolute 변환                                        │  │
│  └─────────────────────────────────────────────────────────────────────────┘  │
│                                    │                                           │
│                                    ▼                                           │
│  ┌─────────────────────────────────────────────────────────────────────────┐  │
│  │  Output: ({"left_arm": (B, T, D), ...}, {info})                         │  │
│  └─────────────────────────────────────────────────────────────────────────┘  │
└───────────────────────────────────────────────────────────────────────────────┘
```

---

## 8. 핵심 파일 참조

### N1.5

| 파일 | 역할 |
|------|------|
| `scripts/inference_service.py` | Entry point |
| `gr00t/eval/service.py` | BaseInferenceServer, BaseInferenceClient |
| `gr00t/eval/robot.py` | RobotInferenceServer, RobotInferenceClient |
| `gr00t/eval/http_service.py` | HTTPInferenceServer, HttpClientPolicy |
| `gr00t/model/policy.py` | Gr00tPolicy |
| `gr00t/experiment/data_config.py` | load_data_config() |

### N1.6

| 파일 | 역할 |
|------|------|
| `gr00t/eval/run_gr00t_server.py` | Entry point |
| `gr00t/policy/server_client.py` | PolicyServer, PolicyClient, MsgSerializer |
| `gr00t/policy/gr00t_policy.py` | Gr00tPolicy, Gr00tSimPolicyWrapper |
| `gr00t/policy/replay_policy.py` | ReplayPolicy |
| `gr00t/model/gr00t_n1d6/processing_gr00t_n1d6.py` | Gr00tN1d6Processor |
| `gr00t/data/state_action/state_action_processor.py` | StateActionProcessor |

---

## 9. 마이그레이션 가이드 (N1.5 → N1.6)

### 9.1 Server 측

1. **HTTP Server 제거**: N1.6에서는 ZMQ만 지원
2. **data_config → modality_config**: 직접 embodiment_configs 사용
3. **denoising_steps 설정**: 모델 체크포인트에서 고정됨

```python
# N1.5
data_config = load_data_config(args.data_config)
policy = Gr00tPolicy(model_path, modality_config=data_config.modality_config(), ...)

# N1.6
policy = Gr00tPolicy(embodiment_tag=EmbodimentTag.GR1, model_path=model_path, device="cuda")
```

### 9.2 Client 측

1. **Observation 형식 변경**: flat keys → nested dict
2. **Action 반환값 변경**: dict → tuple(dict, dict)
3. **get_action 인자**: `config` → `options`

```python
# N1.5
obs = {"video.ego_view": ..., "state.left_arm": ..., "annotation...": ...}
action = client.get_action(obs, config={"denoising_steps": 4})

# N1.6
obs = {"video": {"ego_view": ...}, "state": {"left_arm": ...}, "language": {"task": ...}}
action, info = client.get_action(obs, options=None)
```

### 9.3 HTTP → ZMQ 마이그레이션

HTTP client를 사용 중이라면 ZMQ client로 전환 필요:

```python
# N1.5 HTTP
from gr00t.eval.http_service import HttpClientPolicy
client = HttpClientPolicy(host="0.0.0.0", port=8000)

# N1.6 ZMQ
from gr00t.policy.server_client import PolicyClient
client = PolicyClient(host="localhost", port=5555, strict=False)
```
