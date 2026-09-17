from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
from habitat.config import read_write
from habitat.config.default import get_agent_config
from habitat_baselines.config.default import get_config
from omegaconf import open_dict

from .geometry import habitat_pose_to_T_wc
from .records import Observation


CAMERA_AXIS_ALIGN = np.diag([1.0, -1.0, -1.0, 1.0])


def dataset_annotation_path(
    dataset: str,
    dataset_cfg: dict,
    split: str,
) -> Path:
    name = f"{split}_guide_en.json.gz" if dataset == "rxr" else f"{split}.json.gz"
    return Path(dataset_cfg["annotation_dir"]) / split / name


def build_habitat_config(
    dataset: str,
    split: str,
    camera_cfg: dict,
    data_cfg: dict,
    content_scenes: list[str] | None = None,
    include_depth: bool = True,
    include_horizontal_rgb: bool = False,
):
    dataset_cfg = data_cfg["datasets"][dataset]
    config = get_config(dataset_cfg["internnav_config"])
    with read_write(config):
        config.habitat.dataset.split = split
        config.habitat.dataset.scenes_dir = dataset_cfg.get(
            "scene_root", data_cfg["scene_root"]
        )
        config.habitat.dataset.data_path = str(
            dataset_annotation_path(dataset, dataset_cfg, split)
        )
        if content_scenes is not None:
            config.habitat.dataset.content_scenes = content_scenes
        config.habitat.environment.max_episode_steps = data_cfg["actions"][
            "max_episode_actions"
        ]
        config.habitat.simulator.forward_step_size = data_cfg["actions"][
            "forward_step_m"
        ]
        config.habitat.simulator.turn_angle = data_cfg["actions"]["turn_angle_deg"]
        config.habitat.task.measurements = {}
        sensors = get_agent_config(config.habitat.simulator).sim_sensors
        configured_sensors = [sensors.rgb_sensor]
        if include_depth:
            configured_sensors.append(sensors.depth_sensor)
        for sensor in configured_sensors:
            sensor.width = camera_cfg["camera"]["width"]
            sensor.height = camera_cfg["camera"]["height"]
            sensor.hfov = camera_cfg["camera"]["hfov_deg"]
            sensor.orientation = [
                float(-np.deg2rad(camera_cfg["camera"]["pitch_deg"])),
                0.0,
                0.0,
            ]
        if include_horizontal_rgb:
            horizontal_rgb = copy.deepcopy(sensors.rgb_sensor)
            horizontal_rgb.orientation = [0.0, 0.0, 0.0]
            with open_dict(horizontal_rgb):
                horizontal_rgb.uuid = "horizontal_rgb"
            sensors["horizontal_rgb_sensor"] = horizontal_rgb
        if not include_depth:
            del sensors["depth_sensor"]
    return config


def observation_from_habitat(
    raw_observation: dict,
    sim,
    frame_id: int,
    depth_min_m: float,
    depth_max_m: float,
) -> Observation:
    sensor_state = sim.get_agent_state().sensor_states["rgb"]
    rotation = sensor_state.rotation
    quaternion_xyzw = np.array(
        [rotation.x, rotation.y, rotation.z, rotation.w],
        dtype=np.float64,
    )
    T_wc = habitat_pose_to_T_wc(
        np.asarray(sensor_state.position),
        quaternion_xyzw,
        CAMERA_AXIS_ALIGN,
    )
    forward_w = T_wc[:3, 2]
    yaw_deg = float(np.rad2deg(np.arctan2(forward_w[0], forward_w[2])))
    depth = np.asarray(raw_observation["depth"]).squeeze()
    depth_m = depth * (depth_max_m - depth_min_m) + depth_min_m
    return Observation(
        rgb=np.asarray(raw_observation["rgb"], dtype=np.uint8),
        depth_m=depth_m.astype(np.float32),
        T_wc=T_wc,
        position_w=np.asarray(sim.get_agent_state().position, dtype=np.float64),
        yaw_deg=yaw_deg,
        frame_id=frame_id,
    )

