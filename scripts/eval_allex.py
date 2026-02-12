"""
Evaluate a trained GR00T N1.6 policy model in the remote allex environment.

Example commands:
    # Basic evaluation
    python scripts/eval_allex.py --model-path <checkpoint_path> --modality-config configs/allex_egostereo_ck40_config.py --n-episodes 10

    # Evaluation with video recording and results saving
    python scripts/eval_allex.py --model-path <checkpoint_path> --modality-config configs/allex_egostereo_ck40_config.py --n-episodes 10 --output-dir ./outputs

    # Evaluation with data saving (observation and action data to HDF5)
    python scripts/eval_allex.py --model-path <checkpoint_path> --modality-config configs/allex_egostereo_ck40_config.py --n-episodes 10 --output-dir ./outputs --save-data

    # Evaluation with custom server
    python scripts/eval_allex.py --model-path <checkpoint_path> --modality-config configs/allex_egostereo_ck40_config.py --n-episodes 10 --server-host localhost --server-port 5558

    # Evaluation with RTC (Real-Time Chunking)
    python scripts/eval_allex.py --model-path <checkpoint_path> --modality-config configs/allex_egostereo_ck40_config.py --n-episodes 10 --rtc --execution-horizon 10
"""

import sys
from pathlib import Path

# Add allex_sim_client to path (from rlwrld_isaac)
_ALLEX_CLIENT_PATH = Path(__file__).resolve().parents[2] / "rlwrld_isaac" / "source" / "allex_sim_client"
if _ALLEX_CLIENT_PATH.exists():
    sys.path.insert(0, str(_ALLEX_CLIENT_PATH))

import importlib.util
import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

# Disable tokenizers parallelism to avoid fork warnings
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import h5py
import imageio
import numpy as np
import torch
import tyro
from allex_sim_client import AllexClient, AllexClientConfig

from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.policy.gr00t_policy import Gr00tPolicy


@dataclass
class ArgsConfig:
    """Configuration for evaluating allex policy with GR00T N1.6."""

    model_path: str
    """Path to the model checkpoint directory."""

    modality_config: str = "configs/allex_egostereo_ck40_config.py"
    """Path to the modality config file (.py) that registers the embodiment config."""

    embodiment_tag: str = "NEW_EMBODIMENT"
    """Embodiment tag to use (must match what's registered in modality_config)."""

    n_episodes: int = 30
    """Number of episodes to evaluate."""

    seed: int = 42
    """Random seed for reproducibility."""

    deterministic: bool = True
    """Whether to use deterministic policy."""

    server_host: str = "localhost"
    """Hostname of the allex sim server."""

    server_port: int = 5558
    """Port of the allex sim server."""

    output_dir: str | None = None
    """Directory to save outputs including videos and results (if None, outputs are not saved)."""

    save_data: bool = False
    """Whether to save observation and action data to HDF5 files (saved to output_dir/data if output_dir is provided)."""

    instruction: str = "do the task"
    """Task instruction to use for language conditioning."""

    rtc: bool = False
    """Enable RTC (Real-Time Chunking) smoothing in policy inference."""

    execution_horizon: int | None = None
    """Number of steps to execute per action chunk. If None, uses action_horizon (no overlap)."""

    rtc_frozen_steps: int = 2
    """Number of frozen steps for RTC smoothing."""


def load_modality_config(config_path: str) -> None:
    """Load and execute modality config file to register the embodiment config."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Modality config file not found: {config_path}")

    spec = importlib.util.spec_from_file_location("modality_config", config_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load modality config from: {config_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    print(f"Loaded modality config from: {config_path}")


def normalize_frame_to_uint8(frame: np.ndarray) -> np.ndarray:
    """Convert frame to uint8 format for video recording.

    Args:
        frame: Input frame array (H, W, C)

    Returns:
        Frame normalized to uint8 in range [0, 255]
    """
    if frame.dtype == np.float32 or frame.dtype == np.float64:
        if frame.max() <= 1.0:
            return (frame * 255).astype(np.uint8)
        else:
            return np.clip(frame, 0, 255).astype(np.uint8)
    else:
        return frame.astype(np.uint8)


def save_episode_data(
    data_dir: Path,
    episode_idx: int,
    observations: list[dict],
    actions: list[np.ndarray],
    rewards: list[float],
    total_reward: float,
    length: int,
    success: bool,
    state_keys: list[str],
    video_keys: list[str],
) -> str:
    """Save episode observation and action data to HDF5 file.

    Args:
        data_dir: Directory to save the HDF5 file
        episode_idx: Episode index
        observations: List of observation dictionaries
        actions: List of action arrays (each is shape [action_dim])
        rewards: List of reward values for each step
        total_reward: Total episode reward (sum of rewards)
        length: Episode length
        success: Whether episode was successful
        state_keys: List of state keys
        video_keys: List of video keys

    Returns:
        Filename of the saved HDF5 file
    """
    filename = f"episode_{episode_idx:03d}.hdf5"
    filepath = data_dir / filename

    with h5py.File(filepath, "w") as f:
        # Create observations group
        obs_group = f.create_group("observations")

        # Create images subgroup
        images_group = obs_group.create_group("images")

        # Extract and stack image frames for each video key
        for video_key in video_keys:
            img_frames = []
            for obs in observations:
                img = obs["images"][video_key]
                if isinstance(img, torch.Tensor):
                    img = img.cpu().numpy()
                img = normalize_frame_to_uint8(img)
                img_frames.append(img)
            img_array = np.stack(img_frames, axis=0)  # (T, H, W, C)
            images_group.create_dataset(video_key, data=img_array, compression="gzip")

        # Create state subgroup
        state_group = obs_group.create_group("state")

        # Extract and stack state arrays
        for key in state_keys:
            state_values = []
            for obs in observations:
                state_val = obs["state"][key]
                if isinstance(state_val, torch.Tensor):
                    state_val = state_val.cpu().numpy()
                state_values.append(state_val)
            state_array = np.stack(state_values, axis=0)  # (T, dim)
            state_group.create_dataset(key, data=state_array, compression="gzip")

        # Create actions dataset
        actions_array = np.stack(actions, axis=0)  # (T, action_dim)
        f.create_dataset("actions", data=actions_array, compression="gzip")

        # Create rewards dataset (sequence of step rewards)
        rewards_array = np.array(rewards, dtype=np.float32)  # (T,)
        f.create_dataset("rewards", data=rewards_array, compression="gzip")

        # Create metadata group
        metadata_group = f.create_group("metadata")
        metadata_group.create_dataset("total_reward", data=total_reward)
        metadata_group.create_dataset("length", data=length)
        metadata_group.create_dataset("success", data=success)
        metadata_group.create_dataset("episode_index", data=episode_idx)

    return filename


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Random seed set to: {seed}")


def convert_allex_obs_to_policy_format(
    allex_obs: dict,
    video_keys: list[str],
    state_keys: list[str],
    language_key: str,
    instruction: str,
    batch_size: int,
) -> dict:
    """Convert allex observation format to GR00T N1.6 policy format.

    Args:
        allex_obs: Observation from allex client with format:
            {"images": {key: (B, H, W, C) tensor}, "state": {key: (B, D) tensor}}
        video_keys: List of video keys to extract
        state_keys: List of state keys to extract
        language_key: Language modality key
        instruction: Task instruction string
        batch_size: Batch size

    Returns:
        Policy observation with format:
            {"video": {key: (B, T, H, W, C) uint8}, "state": {key: (B, T, D) float32},
             "language": {key: [[str]] * B}}
    """
    policy_obs = {
        "video": {},
        "state": {},
        "language": {},
    }

    # Convert video observations
    for key in video_keys:
        img = allex_obs["images"][key]
        if isinstance(img, torch.Tensor):
            img = img.cpu().numpy()
        # Add temporal dimension: (B, H, W, C) -> (B, 1, H, W, C)
        img = img[:, np.newaxis].astype(np.uint8)
        policy_obs["video"][key] = img

    # Convert state observations
    for key in state_keys:
        state = allex_obs["state"][key]
        if isinstance(state, torch.Tensor):
            state = state.cpu().numpy()
        # Add temporal dimension: (B, D) -> (B, 1, D)
        state = state[:, np.newaxis].astype(np.float32)
        policy_obs["state"][key] = state

    # Add language instruction
    # Format: [[instruction]] * batch_size (list of list of strings)
    policy_obs["language"][language_key] = [[instruction] for _ in range(batch_size)]

    return policy_obs


def reset_with_stabilization(
    client: AllexClient,
    policy: "Gr00tPolicy",
    seed: int,
    *,
    video_keys: list[str],
    state_keys: list[str],
    action_keys: list[str],
    language_key: str,
    instruction: str,
    n_envs: int,
) -> tuple[dict, dict]:
    """Reset the environment, handling the two-phase POLICY_ACTION stabilization protocol.

    1. Calls ``client.reset(seed)``
    2. If the server returns ``needs_stabilization``, runs the policy on the initial
       observation, takes the first action step, and calls ``client.stabilize(action)``
    3. Returns the final ``(obs, info)``
    """
    obs, info = client.reset(seed=seed)

    if info.get("needs_stabilization"):
        # Build a policy observation from the initial obs
        policy_obs = convert_allex_obs_to_policy_format(
            allex_obs=obs,
            video_keys=video_keys,
            state_keys=state_keys,
            language_key=language_key,
            instruction=instruction,
            batch_size=n_envs,
        )
        action_dict, _ = policy.get_action(policy_obs)
        # Take the first timestep from the action chunk and concatenate keys
        action_arrays = [
            action_dict[action_key][:, 0, :] for action_key in action_keys
        ]
        action = np.concatenate(action_arrays, axis=1)  # (n_envs, action_dim)
        obs, info = client.stabilize(action)

    return obs, info


def main(args: ArgsConfig):
    print("=" * 60)
    print("GR00T N1.6 Policy Evaluation on allex (remote)")
    print("=" * 60)
    print(f"Model path: {args.model_path}")
    print(f"Modality config: {args.modality_config}")
    print(f"Embodiment tag: {args.embodiment_tag}")
    print(f"Episodes: {args.n_episodes}")
    print(f"Server: {args.server_host}:{args.server_port}")
    print(f"Instruction: {args.instruction}")
    print(f"RTC enabled: {args.rtc}")
    if args.output_dir is not None:
        print(f"Output directory: {args.output_dir}")
    print("=" * 60)

    # Create output directories if specified
    video_dir = None
    data_dir = None
    if args.output_dir is not None:
        output_path = Path(args.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        video_dir = output_path / "videos"
        video_dir.mkdir(parents=True, exist_ok=True)
        print(f"\nCreated output directory: {output_path.absolute()}")
        print(f"Videos will be saved to: {video_dir.absolute()}")

        if args.save_data:
            data_dir = output_path / "data"
            data_dir.mkdir(parents=True, exist_ok=True)
            print(f"Data will be saved to: {data_dir.absolute()}")

    # Load modality config (this registers the embodiment config)
    print("\nLoading modality config...")
    load_modality_config(args.modality_config)

    # Get embodiment tag
    embodiment_tag = EmbodimentTag[args.embodiment_tag]

    # Create policy
    print("\nLoading GR00T N1.6 policy...")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    policy = Gr00tPolicy(
        embodiment_tag=embodiment_tag,
        model_path=args.model_path,
        device=device,
        strict=False,
    )
    print(f"Policy loaded on device: {device}")

    # Get modality config from policy
    modality_configs = policy.get_modality_config()
    video_keys = modality_configs["video"].modality_keys
    state_keys = modality_configs["state"].modality_keys
    action_keys = modality_configs["action"].modality_keys
    language_key = modality_configs["language"].modality_keys[0]
    action_horizon = len(modality_configs["action"].delta_indices)

    print(f"\nModality configuration:")
    print(f"  Video keys: {video_keys}")
    print(f"  State keys: {state_keys}")
    print(f"  Action keys: {action_keys}")
    print(f"  Language key: {language_key}")
    print(f"  Action horizon: {action_horizon}")

    # Create allex client
    print(f"\nConnecting to allex sim server at {args.server_host}:{args.server_port}...")
    client_config = AllexClientConfig(
        server_host=args.server_host,
        server_port=args.server_port,
    )
    client = AllexClient(client_config)

    # Get environment info
    env_info = client.info()
    print(f"Environment info: {env_info}")

    # Get number of parallel environments from server
    n_envs = env_info["num_envs"]
    print(f"Parallel envs (batch size): {n_envs}")

    # RTC configuration
    rtc_enabled = args.rtc
    execution_horizon = args.execution_horizon if args.execution_horizon is not None else action_horizon
    rtc_overlap_steps = action_horizon - execution_horizon

    if rtc_enabled:
        if execution_horizon > action_horizon:
            raise ValueError(f"execution_horizon ({execution_horizon}) cannot exceed action_horizon ({action_horizon})")
        if args.rtc_frozen_steps > rtc_overlap_steps:
            raise ValueError(f"rtc_frozen_steps ({args.rtc_frozen_steps}) cannot exceed overlap_steps ({rtc_overlap_steps})")
        print(f"\nRTC mode: ENABLED")
        print(f"  Action horizon: {action_horizon}")
        print(f"  Execution horizon: {execution_horizon}")
        print(f"  Overlap steps: {rtc_overlap_steps}")
        print(f"  Frozen steps: {args.rtc_frozen_steps}")

    # Run evaluation
    print(f"\nStarting evaluation with batch size {n_envs}...")
    is_recording = video_dir is not None
    is_saving_data = data_dir is not None
    if is_recording:
        print(f"Recording videos for all episodes")
    if is_saving_data:
        print(f"Saving observation and action data for all episodes")

    start_time = time.time()
    episode_rewards = []
    episode_lengths = []
    episode_successes = []
    episode_details = []  # Store detailed information for each episode

    # Initialize tracking variables
    completed_episodes = 0
    current_rewards = [0.0] * n_envs
    current_lengths = [0] * n_envs
    env_episode_counts = [0] * n_envs  # Track episodes per environment
    env_done = [False] * n_envs  # Track which environments are done
    env_success = [False] * n_envs  # Track success status when environment finishes
    env_processed = [False] * n_envs  # Track which environments have been processed

    # Pre-assign episode IDs to environments (round-robin)
    remaining_episode_ids_per_env = [[] for _ in range(n_envs)]
    for episode_id in range(args.n_episodes):
        remaining_episode_ids_per_env[episode_id % n_envs].append(episode_id)

    # Seed tracking
    next_seed = args.seed

    # Video recording buffers
    video_frames = [[] for _ in range(n_envs)]

    # Data saving buffers
    episode_obs_buffer = [[] for _ in range(n_envs)]
    episode_action_buffer = [[] for _ in range(n_envs)]
    episode_reward_buffer = [[] for _ in range(n_envs)]

    # RTC tracking - store previous action for RTC smoothing
    prev_action_dict = None

    # Initial reset with seed
    if args.deterministic:
        set_seed(next_seed)
    obs, info = reset_with_stabilization(
        client, policy, next_seed,
        video_keys=video_keys, state_keys=state_keys, action_keys=action_keys,
        language_key=language_key, instruction=args.instruction, n_envs=n_envs,
    )
    next_seed += 1

    # Capture initial frames for video recording
    if is_recording:
        img_tensor = obs["images"][video_keys[0]]  # (batch_size, H, W, C)
        if isinstance(img_tensor, torch.Tensor):
            img_array = img_tensor.cpu().numpy()
        else:
            img_array = np.array(img_tensor)

        for env_idx in range(n_envs):
            if len(remaining_episode_ids_per_env[env_idx]) > 0:
                frame = normalize_frame_to_uint8(img_array[env_idx])
                video_frames[env_idx].append(frame)

    # Store initial observations for data saving
    if is_saving_data:
        for env_idx in range(n_envs):
            if len(remaining_episode_ids_per_env[env_idx]) > 0:
                obs_dict = {
                    "images": {k: obs["images"][k][env_idx] for k in video_keys},
                    "state": {key: obs["state"][key][env_idx] for key in state_keys},
                }
                episode_obs_buffer[env_idx].append(obs_dict)

    while completed_episodes < args.n_episodes:
        # Convert observations to policy format
        policy_obs = convert_allex_obs_to_policy_format(
            allex_obs=obs,
            video_keys=video_keys,
            state_keys=state_keys,
            language_key=language_key,
            instruction=args.instruction,
            batch_size=n_envs,
        )

        # Add previous action for RTC smoothing (if available)
        if rtc_enabled and prev_action_dict is not None:
            policy_obs["action"] = prev_action_dict

        # Build RTC options
        options = None
        if rtc_enabled:
            options = {
                "rtc_overlap_steps": rtc_overlap_steps,
                "rtc_frozen_steps": args.rtc_frozen_steps,
            }

        # Get action chunk from policy
        action_dict, policy_info = policy.get_action(policy_obs, options=options)

        # Store action for RTC smoothing in next iteration
        if rtc_enabled:
            prev_action_dict = {k: v.copy() for k, v in action_dict.items()}

        # Initialize variables for success tracking
        is_success_list = [False] * n_envs

        # Execute execution_horizon steps from the action chunk
        for action_step in range(execution_horizon):
            # Convert action dict to allex format for this step
            # Concatenate actions in the same order as action_keys
            action_arrays = [
                action_dict[action_key][:, action_step, :] for action_key in action_keys
            ]
            actions = np.concatenate(action_arrays, axis=1)  # (batch_size, action_dim)

            # Step environment
            obs, rewards, terminated, truncated, infos = client.step(actions)

            # Convert tensor outputs to lists
            rewards_list = rewards.cpu().numpy().tolist()
            terminated_list = terminated.cpu().numpy().tolist()
            truncated_list = truncated.cpu().numpy().tolist()
            is_success_list = infos["is_success"] if "is_success" in infos else [False] * n_envs

            # Capture frames for video recording
            if is_recording:
                img_tensor = obs["images"][video_keys[0]]  # (batch_size, H, W, C)
                if isinstance(img_tensor, torch.Tensor):
                    img_array = img_tensor.cpu().numpy()
                else:
                    img_array = np.array(img_tensor)

                for env_idx in range(n_envs):
                    if not env_done[env_idx] and len(remaining_episode_ids_per_env[env_idx]) > 0:
                        frame = normalize_frame_to_uint8(img_array[env_idx])
                        video_frames[env_idx].append(frame)

            # Store observations and actions for data saving
            if is_saving_data:
                for env_idx in range(n_envs):
                    if not env_done[env_idx] and len(remaining_episode_ids_per_env[env_idx]) > 0:
                        obs_dict = {
                            "images": {k: obs["images"][k][env_idx] for k in video_keys},
                            "state": {
                                key: obs["state"][key][env_idx] for key in state_keys
                            },
                        }
                        episode_obs_buffer[env_idx].append(obs_dict)
                        episode_action_buffer[env_idx].append(actions[env_idx].copy())
                        episode_reward_buffer[env_idx].append(float(rewards_list[env_idx]))

            # Update episode tracking
            for env_idx in range(n_envs):
                if not env_done[env_idx]:
                    current_rewards[env_idx] += float(rewards_list[env_idx])
                    current_lengths[env_idx] += 1

                    if terminated_list[env_idx] or truncated_list[env_idx]:
                        env_done[env_idx] = True
                        env_success[env_idx] = bool(is_success_list[env_idx])

            if completed_episodes >= args.n_episodes:
                break

        # Process all environments that finished
        for env_idx in range(n_envs):
            if (
                env_done[env_idx]
                and not env_processed[env_idx]
                and len(remaining_episode_ids_per_env[env_idx]) > 0
            ):
                episode_id = remaining_episode_ids_per_env[env_idx].pop(0)

                success = env_success[env_idx]
                episode_rewards.append(current_rewards[env_idx])
                episode_lengths.append(current_lengths[env_idx])
                episode_successes.append(success)

                # Save video
                video_marker = ""
                video_filename = None
                if is_recording and len(video_frames[env_idx]) > 0:
                    assert video_dir is not None
                    video_filename = f"ep{episode_id:03d}.mp4"
                    video_path = video_dir / video_filename
                    imageio.mimsave(video_path, video_frames[env_idx], fps=20, codec="libx264")
                    video_marker = " [VIDEO]"
                    video_frames[env_idx] = []

                # Save data
                data_marker = ""
                data_filename = None
                if is_saving_data and len(episode_obs_buffer[env_idx]) > 0:
                    assert data_dir is not None
                    data_filename = save_episode_data(
                        data_dir=data_dir,
                        episode_idx=episode_id,
                        observations=episode_obs_buffer[env_idx],
                        actions=episode_action_buffer[env_idx],
                        rewards=episode_reward_buffer[env_idx],
                        total_reward=current_rewards[env_idx],
                        length=current_lengths[env_idx],
                        success=success,
                        state_keys=state_keys,
                        video_keys=video_keys,
                    )
                    data_marker = " [DATA]"

                # Store episode details
                episode_info = {
                    "episode": episode_id,
                    "reward": float(current_rewards[env_idx]),
                    "length": int(current_lengths[env_idx]),
                    "success": bool(success),
                    "video": video_filename,
                    "data": data_filename,
                }
                episode_details.append(episode_info)

                completed_episodes += 1
                env_episode_counts[env_idx] += 1

                print(
                    f"Episode {episode_id} (env {env_idx}) completed{video_marker}{data_marker}: "
                    f"Reward={current_rewards[env_idx]:.2f}, "
                    f"Length={current_lengths[env_idx]}, "
                    f"Success={success}"
                )

                env_processed[env_idx] = True

        # If all active environments are done, reset them all
        if all(env_done[i] or len(remaining_episode_ids_per_env[i]) == 0 for i in range(n_envs)):
            if args.deterministic:
                set_seed(next_seed)
            obs, info = reset_with_stabilization(
                client, policy, next_seed,
                video_keys=video_keys, state_keys=state_keys, action_keys=action_keys,
                language_key=language_key, instruction=args.instruction, n_envs=n_envs,
            )
            next_seed += 1

            # Reset prev_action for RTC when environment resets
            if rtc_enabled:
                prev_action_dict = None

            # Reset tracking for active environments
            for env_idx in range(n_envs):
                if len(remaining_episode_ids_per_env[env_idx]) > 0:
                    current_rewards[env_idx] = 0.0
                    current_lengths[env_idx] = 0
                    env_done[env_idx] = False
                    env_success[env_idx] = False
                    env_processed[env_idx] = False
                    video_frames[env_idx] = []
                    episode_obs_buffer[env_idx] = []
                    episode_action_buffer[env_idx] = []
                    episode_reward_buffer[env_idx] = []

            # Capture initial frames for video recording
            if is_recording:
                img_tensor = obs["images"][video_keys[0]]
                if isinstance(img_tensor, torch.Tensor):
                    img_array = img_tensor.cpu().numpy()
                else:
                    img_array = np.array(img_tensor)

                for env_idx in range(n_envs):
                    if len(remaining_episode_ids_per_env[env_idx]) > 0:
                        frame = normalize_frame_to_uint8(img_array[env_idx])
                        video_frames[env_idx].append(frame)

            # Store initial observations for data saving
            if is_saving_data:
                for env_idx in range(n_envs):
                    if len(remaining_episode_ids_per_env[env_idx]) > 0:
                        obs_dict = {
                            "images": {k: obs["images"][k][env_idx] for k in video_keys},
                            "state": {
                                key: obs["state"][key][env_idx] for key in state_keys
                            },
                        }
                        episode_obs_buffer[env_idx].append(obs_dict)

    # Print final statistics
    total_time = time.time() - start_time
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    print(f"Total episodes: {args.n_episodes}")
    print(f"Parallel environments (batch size): {n_envs}")
    print(f"Total time: {total_time:.2f}s ({total_time/args.n_episodes:.2f}s per episode)")
    print(f"Average reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"Average length: {np.mean(episode_lengths):.1f} ± {np.std(episode_lengths):.1f}")
    print(
        f"Success rate: {np.mean(episode_successes) * 100:.1f}% ({sum(episode_successes)}/{args.n_episodes})"
    )
    if video_dir is not None:
        print(f"Videos recorded: {args.n_episodes} (saved to {video_dir})")
    if data_dir is not None:
        print(f"Data files saved: {args.n_episodes} (saved to {data_dir})")
    print("=" * 60)

    # Save results to JSON file if output_dir is specified
    if args.output_dir is not None:
        results = {
            "config": {
                "model_path": args.model_path,
                "modality_config": args.modality_config,
                "embodiment_tag": args.embodiment_tag,
                "n_episodes": args.n_episodes,
                "n_envs": n_envs,
                "seed": args.seed,
                "server_host": args.server_host,
                "server_port": args.server_port,
                "instruction": args.instruction,
                "rtc_enabled": rtc_enabled,
                "action_horizon": action_horizon,
                "execution_horizon": execution_horizon,
                "rtc_overlap_steps": rtc_overlap_steps if rtc_enabled else None,
                "rtc_frozen_steps": args.rtc_frozen_steps if rtc_enabled else None,
            },
            "summary": {
                "total_episodes": args.n_episodes,
                "total_time": float(total_time),
                "time_per_episode": float(total_time / args.n_episodes),
                "mean_reward": float(np.mean(episode_rewards)),
                "std_reward": float(np.std(episode_rewards)),
                "mean_length": float(np.mean(episode_lengths)),
                "std_length": float(np.std(episode_lengths)),
                "success_rate": float(np.mean(episode_successes)),
                "success_count": int(sum(episode_successes)),
                "videos_recorded": args.n_episodes if video_dir is not None else 0,
            },
            "episodes": episode_details,
        }

        results_path = Path(args.output_dir) / "results.json"
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {results_path.absolute()}")

    client.close()
    print("\nEvaluation completed!")


if __name__ == "__main__":
    config = tyro.cli(ArgsConfig)
    main(config)
