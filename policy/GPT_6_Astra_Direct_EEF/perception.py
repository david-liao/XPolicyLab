"""Perception ablations for the Cartesian Inspect agent.

Each mode hands the RGB-only agent one more source of 3D information, so a sweep
can attribute a change in grasp success to it:

- ``calib``: camera intrinsics and poses, exposed as pixel/world queries. A
  pixel is placed where its viewing ray meets a horizontal plane the model names.
- ``depth``: the same queries, with the pixel placed at its rendered metric
  depth. Needs an env config that renders ``distance_to_image_plane``.
- ``oracle``: the simulator's pose and extents of every labelled object, listed
  with each observation. A diagnostic upper bound, not a deployable sensor.

``off`` is the RGB-only agent unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from XPolicyLab.policy.GPT_6_Astra_Direct_EEF.inspect.policy import (
    InfrastructureFailure,
)
from XPolicyLab.policy.GPT_6_Astra_Direct_EEF.inspect.types import Observation

from . import pose
from .policy import EefAgentPolicy, _function

MODES = ("off", "calib", "depth", "oracle")
_QUERY_TOOLS = ("pixel_to_world", "world_to_pixel")
_MAX_POINTS = 10
#: Farther than anything on the bench; the renderer reports misses as inf or far plane.
_MAX_DEPTH_M = 5.0
#: Half-width of the window searched when the exact pixel holds no surface.
_DEPTH_FALLBACK_RADIUS = 2


def perception_mode(env: Mapping[str, str]) -> str:
    mode = str(env.get("L4_INSPECT_PERCEPTION", "off") or "off").strip().lower()
    if mode not in MODES:
        raise InfrastructureFailure(
            f"L4_INSPECT_PERCEPTION={mode!r}; expected one of {', '.join(MODES)}"
        )
    return mode


def _as_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


def _quat_wxyz_to_matrix(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(quat, dtype=np.float64).reshape(4) / np.linalg.norm(quat)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


class SceneGeometry:
    """Camera geometry and object poses of one RoboDojo env, in the policy's world frame.

    The policy's world frame is the env-relative frame its grasp points and the
    layout poses are reported in; the camera prims live in the stage frame, which
    is offset by the env origin.
    """

    def __init__(self, task_env: Any) -> None:
        self._task_env = task_env
        self._env_idx = int(getattr(task_env, "env_idx", 0) or 0)
        manager = task_env.camera_manager
        self.cameras = dict(
            zip(manager.camera_names[self._env_idx], manager.cameras[self._env_idx], strict=True)
        )
        origins = task_env.scene_manager.env_origins
        self._origin = _as_numpy(origins[self._env_idx]).reshape(3)
        self._layout = task_env.scene_manager.layout_manager
        self._local_boxes: dict[str, np.ndarray | None] = {}

    # ------------------------------------------------------------------ #
    # Cameras
    # ------------------------------------------------------------------ #

    def _matrices(self, camera: str) -> tuple[np.ndarray, np.ndarray]:
        """Intrinsics, and the ROS-axes view matrix (stage frame to camera frame)."""
        import isaacsim.core.utils.numpy as np_utils

        cam = self.cameras[camera]
        intrinsics = np.asarray(
            cam.get_intrinsics_matrix(device="cpu", backend_utils_cls=np_utils), dtype=np.float64
        )
        view = np.asarray(
            cam.get_view_matrix_ros(device="cpu", backend_utils_cls=np_utils), dtype=np.float64
        )
        return intrinsics, view

    def resolution(self, camera: str) -> tuple[int, int]:
        width, height = self.cameras[camera].get_resolution()
        return int(width), int(height)

    def pixel_ray(self, camera: str, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
        """Camera centre and the ray through (u, v) scaled to unit camera-frame depth."""
        intrinsics, view = self._matrices(camera)
        cam_to_world = np.linalg.inv(view)
        direction_cam = np.linalg.inv(intrinsics) @ np.array([u, v, 1.0])
        centre = cam_to_world[:3, 3] - self._origin
        return centre, cam_to_world[:3, :3] @ direction_cam

    def pixel_at_depth(self, camera: str, u: float, v: float, depth: float) -> np.ndarray:
        centre, direction = self.pixel_ray(camera, u, v)
        return centre + depth * direction

    def pixel_on_plane(self, camera: str, u: float, v: float, plane_z: float) -> np.ndarray | None:
        centre, direction = self.pixel_ray(camera, u, v)
        if abs(direction[2]) < 1e-9:
            return None
        scale = (plane_z - centre[2]) / direction[2]
        if scale <= 0:
            return None
        return centre + scale * direction

    def world_to_pixel(self, camera: str, point: np.ndarray) -> tuple[float, float] | None:
        intrinsics, view = self._matrices(camera)
        in_cam = view[:3, :3] @ (np.asarray(point, dtype=np.float64) + self._origin) + view[:3, 3]
        if in_cam[2] <= 1e-6:
            return None
        projected = intrinsics @ (in_cam / in_cam[2])
        return float(projected[0]), float(projected[1])

    # ------------------------------------------------------------------ #
    # Objects
    # ------------------------------------------------------------------ #

    def _labelled_instances(self) -> list[tuple[str, str]]:
        found = []
        for records in self._layout.object_records_by_type.values():
            for record in records.layout_records_by_env[self._env_idx]:
                label = record.get("label")
                if label is not None and record.get("inst_name"):
                    found.append((str(label), str(record["inst_name"])))
        return sorted(found)

    def _local_box(self, inst_name: str) -> np.ndarray | None:
        if inst_name not in self._local_boxes:
            points = self._layout.get_instance_bbox_vertices(
                inst_name=inst_name, env_idx=self._env_idx
            )
            box = None
            if isinstance(points, np.ndarray) and points.size and points.shape[-1] == 3:
                box = points.reshape(-1, 3)
            self._local_boxes[inst_name] = box
        return self._local_boxes[inst_name]

    def objects(self) -> list[dict[str, Any]]:
        """Live pose of each labelled object, with its box the way the reward checks measure it."""
        listed = []
        for label, inst_name in self._labelled_instances():
            position, rotation = self._layout.get_instance_pose(
                inst_name=inst_name, env_idx=self._env_idx
            )
            if position is None or rotation is None:
                continue
            position = np.asarray(position, dtype=np.float64).reshape(3)
            matrix = _quat_wxyz_to_matrix(np.asarray(rotation, dtype=np.float64))
            metadata = self._layout.get_instance_metadata(
                inst_name=inst_name, env_idx=self._env_idx
            ) or {}
            entry: dict[str, Any] = {
                "label": label,
                "category": metadata.get("model_name"),
                "origin": position,
                "yaw_deg": float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0]))),
            }
            box = self._local_box(inst_name)
            if box is not None:
                corners = box @ matrix.T + position
                low, high = corners.min(axis=0), corners.max(axis=0)
                entry["centre"] = (low + high) / 2
                entry["extents"] = high - low
            listed.append(entry)
        return listed


class PerceptionEefPolicy(EefAgentPolicy):
    """The Cartesian agent with one extra source of 3D information."""

    def __init__(self, *, mode: str, scene: SceneGeometry, **kwargs: Any) -> None:
        if mode not in MODES or mode == "off":
            raise InfrastructureFailure(f"PerceptionEefPolicy needs a perception mode, got {mode!r}")
        # The tool schemas name the cameras, so both are needed before the base
        # constructor builds the tools.
        self._mode = mode
        self._scene = scene
        self._latest: Observation | None = None
        super().__init__(**kwargs)

    # ------------------------------------------------------------------ #
    # Prompt and tools
    # ------------------------------------------------------------------ #

    def _perception_text(self) -> str:
        if self._mode == "oracle":
            return (
                "Every observation also lists the simulator's true pose of each "
                "labelled object: its box centre, world-axis extents and yaw, in "
                "the same world frame move_eef takes. Use those numbers rather "
                "than estimating positions from the images."
            )
        if self._mode == "depth":
            locate = (
                "pixel_to_world returns the world point seen at a pixel, from that "
                "camera's rendered metric depth"
            )
        else:
            locate = (
                "pixel_to_world turns a pixel into the world point where its viewing "
                "ray meets a horizontal plane at the height you name (the table "
                f"surface is z = {pose.TABLE_SURFACE_Z:.3f}); no depth is available"
            )
        width, height = self._scene.resolution(next(iter(self._scene.cameras)))
        return (
            f"The cameras are calibrated: {locate}, and world_to_pixel shows where "
            "world points appear in each camera. Both refer to the latest images. "
            f"Images are {width}x{height} pixels with (0, 0) at the top-left, u "
            "growing to the right and v downward. A query moves nothing and "
            "spends no env steps, but it is a turn and spends one LLM call, so "
            f"batch up to {_MAX_POINTS} points into one call."
        )

    def _build_tools(self, action_spec: Any) -> list[dict[str, Any]]:
        tools = super()._build_tools(action_spec)
        if self._mode == "oracle":
            return tools
        cameras = sorted(self._scene.cameras)
        pixel_point: dict[str, Any] = {
            "type": "object",
            "properties": {
                "camera": {"type": "string", "enum": cameras},
                "u": {"type": "number", "description": "Pixel column, 0 at the left edge."},
                "v": {"type": "number", "description": "Pixel row, 0 at the top edge."},
            },
            "required": ["camera", "u", "v"],
        }
        if self._mode == "calib":
            pixel_point["properties"]["plane_z"] = {
                "type": "number",
                "description": (
                    "World z of the horizontal plane the pixel lies on, for example "
                    "the top of the object. Defaults to the table surface."
                ),
            }
        pixel_to_world = _function(
            "pixel_to_world",
            "Locate pixels of the latest camera images in the world frame move_eef takes.",
            {
                "type": "object",
                "properties": {
                    "points": {
                        "type": "array",
                        "items": pixel_point,
                        "minItems": 1,
                        "maxItems": _MAX_POINTS,
                    },
                },
                "required": ["points"],
            },
        )
        world_to_pixel = _function(
            "world_to_pixel",
            "Project world points into every camera's latest image.",
            {
                "type": "object",
                "properties": {
                    "points": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "x": {"type": "number"},
                                "y": {"type": "number"},
                                "z": {"type": "number"},
                            },
                            "required": ["x", "y", "z"],
                        },
                        "minItems": 1,
                        "maxItems": _MAX_POINTS,
                    },
                },
                "required": ["points"],
            },
        )
        return [*tools, pixel_to_world, world_to_pixel]

    # ------------------------------------------------------------------ #
    # Observation
    # ------------------------------------------------------------------ #

    def _observation_message(self, observation: Observation) -> dict[str, Any]:
        if self._mode == "depth" and not observation.extra.get("depth"):
            raise InfrastructureFailure(
                "L4_INSPECT_PERCEPTION=depth but the observation carries no depth; "
                "run with an env config that renders distance_to_image_plane "
                "(env_cfg/arx_x5_depth.yml)"
            )
        self._latest = observation
        return super()._observation_message(observation)

    def _state_block(self, observation: Observation) -> str:
        block = super()._state_block(observation)
        if self._mode != "oracle":
            return block
        lines = ["Simulator object poses (true values; metres, degrees):"]
        for entry in self._scene.objects():
            category = f" ({entry['category']})" if entry.get("category") else ""
            if "centre" in entry:
                x, y, z = entry["centre"]
                dx, dy, dz = entry["extents"]
                lines.append(
                    f"{entry['label']}{category}: centre x={x:.4f} y={y:.4f} z={z:.4f}, "
                    f"extents dx={dx:.4f} dy={dy:.4f} dz={dz:.4f}, yaw={entry['yaw_deg']:.1f}"
                )
            else:
                x, y, z = entry["origin"]
                lines.append(
                    f"{entry['label']}{category}: origin x={x:.4f} y={y:.4f} z={z:.4f}, "
                    f"yaw={entry['yaw_deg']:.1f}"
                )
        if len(lines) == 1:
            lines.append("none reported")
        return block + "\n" + "\n".join(lines)

    # ------------------------------------------------------------------ #
    # Queries
    # ------------------------------------------------------------------ #

    def _handle_query_tool(
        self, name: str, arguments: Mapping[str, Any], observation: Observation
    ) -> str | None:
        if self._mode == "oracle" or name not in _QUERY_TOOLS:
            return None
        points = arguments.get("points")
        if not isinstance(points, list) or not points:
            return f"{name}.points must be a non-empty list"
        if len(points) > _MAX_POINTS:
            return f"{name} takes at most {_MAX_POINTS} points per call"
        lines = []
        for index, point in enumerate(points, start=1):
            if not isinstance(point, Mapping):
                lines.append(f"{index}. not an object")
                continue
            try:
                if name == "pixel_to_world":
                    lines.append(f"{index}. {self._locate_pixel(point, observation)}")
                else:
                    lines.append(f"{index}. {self._project_point(point)}")
            except (TypeError, ValueError, KeyError) as error:
                lines.append(f"{index}. invalid point: {error}")
        return "\n".join(lines)

    def _locate_pixel(self, point: Mapping[str, Any], observation: Observation) -> str:
        camera = str(point["camera"])
        if camera not in self._scene.cameras:
            return f"unknown camera {camera!r}; choose one of {', '.join(sorted(self._scene.cameras))}"
        u, v = float(point["u"]), float(point["v"])
        width, height = self._scene.resolution(camera)
        if not (0 <= u < width and 0 <= v < height):
            return f"{camera} ({u:.0f}, {v:.0f}) is outside the {width}x{height} image"
        where = f"{camera} ({u:.0f}, {v:.0f})"
        if self._mode == "calib":
            plane_z = float(point.get("plane_z", pose.TABLE_SURFACE_Z))
            located = self._scene.pixel_on_plane(camera, u, v, plane_z)
            if located is None:
                return f"{where}: the viewing ray never reaches z = {plane_z:.4f}"
            return f"{where} on z = {plane_z:.4f} -> {_xyz(located)}"
        depth_image = (observation.extra.get("depth") or {}).get(camera)
        if depth_image is None:
            return f"{where}: no depth image for this camera"
        depth = _depth_at(np.asarray(depth_image, dtype=np.float64), u, v)
        if depth is None:
            return f"{where}: no surface within range at this pixel"
        located = self._scene.pixel_at_depth(camera, u, v, depth)
        return f"{where} depth {depth:.3f} m -> {_xyz(located)}"

    def _project_point(self, point: Mapping[str, Any]) -> str:
        world = np.array([float(point["x"]), float(point["y"]), float(point["z"])])
        parts = []
        for camera in sorted(self._scene.cameras):
            width, height = self._scene.resolution(camera)
            pixel = self._scene.world_to_pixel(camera, world)
            if pixel is None:
                parts.append(f"{camera} behind the camera")
            elif 0 <= pixel[0] < width and 0 <= pixel[1] < height:
                parts.append(f"{camera} ({pixel[0]:.0f}, {pixel[1]:.0f})")
            else:
                parts.append(f"{camera} out of view ({pixel[0]:.0f}, {pixel[1]:.0f})")
        return f"{_xyz(world)} -> " + "; ".join(parts)

    def audit_config(self) -> dict[str, Any]:
        config = super().audit_config()
        config["policy_config"]["perception"] = self._mode
        return config


def _depth_at(depth: np.ndarray, u: float, v: float) -> float | None:
    """Depth at the pixel, or the median of valid neighbours when it holds none."""
    depth = depth.reshape(depth.shape[0], depth.shape[1])
    row = int(np.clip(round(v), 0, depth.shape[0] - 1))
    col = int(np.clip(round(u), 0, depth.shape[1] - 1))
    value = depth[row, col]
    if np.isfinite(value) and 0.0 < value < _MAX_DEPTH_M:
        return float(value)
    radius = _DEPTH_FALLBACK_RADIUS
    window = depth[
        max(0, row - radius) : row + radius + 1, max(0, col - radius) : col + radius + 1
    ]
    valid = window[np.isfinite(window) & (window > 0.0) & (window < _MAX_DEPTH_M)]
    return float(np.median(valid)) if valid.size else None


def _xyz(point: np.ndarray) -> str:
    x, y, z = (float(value) for value in point)
    return f"x={x:.4f} y={y:.4f} z={z:.4f}"
