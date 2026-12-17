"""Inference-only Cyclo Lab policy adapter for the mjlab K1 course.

Contract: trained proprioception [B,390], map [B,2,11,17], raw action [B,23].
The adapter fails explicitly if key target-environment contract fields do not match.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
import yaml


DIMS = (3, 3, 3, 23, 23, 23)
HISTORY = 5


def field(obj, *names):
    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)
    raise RuntimeError(f"{type(obj).__name__}: missing required field {names}")


def index_order(source, target):
    source = list(source)
    if len(set(source)) != len(source):
        raise RuntimeError("Duplicate joint names in source")
    absent = set(target) - set(source)
    if absent:
        raise RuntimeError(f"Joint names not found: {sorted(absent)}; available={source}")
    return [source.index(name) for name in target]


def expand_param(value, batch, dim, device):
    value = torch.as_tensor(value, dtype=torch.float32, device=device)
    try:
        return value.broadcast_to((batch, dim))
    except RuntimeError as exc:
        raise RuntimeError(f"Cannot broadcast action parameter {tuple(value.shape)} to {(batch, dim)}") from exc


def yaw_from_wxyz(q):
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def reconstruct_map(hit, distance, sensor_pos, yaw, reference_offset):
    """Reindex world hit XY using yaw-aligned local coordinates, rather than reshape.

    Assumes rays are vertical, centered at the torso frame in XY, and cover
    [-.8,.8] x [-.5,.5] with 0.1 m spacing. Verify during the initial flat scan.
    Invalid hits are masked before scattering.
    """
    if hit.ndim != 3 or hit.shape[1:] != (187, 3):
        raise RuntimeError(f"Expected [B,187,3] ray hits, got {tuple(hit.shape)}")
    if distance.shape == (*hit.shape[:2], 1):
        distance = distance.squeeze(-1)
    if distance.shape != hit.shape[:2]:
        raise RuntimeError(f"Unexpected ray distance shape {tuple(distance.shape)}")

    valid = torch.isfinite(hit).all(-1) & torch.isfinite(distance) & (distance >= 0)
    safe_hit = torch.where(valid.unsqueeze(-1), hit, sensor_pos[:, None, :])
    dx, dy = (safe_hit[..., :2] - sensor_pos[:, None, :2]).unbind(-1)
    c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    x, y = c * dx + s * dy, -s * dx + c * dy
    u, v = (x + 0.8) / 0.1, (y + 0.5) / 0.1
    ix, iy = u.round().long(), v.round().long()
    in_grid = (ix >= 0) & (ix < 17) & (iy >= 0) & (iy < 11)
    on_grid = ((u - ix).abs() <= 0.05) & ((v - iy).abs() <= 0.05)
    if (valid & ~(in_grid & on_grid)).any():
        raise RuntimeError("Valid ray hits do not match the original yaw-aligned 17x11 grid. Check ray origin, alignment, and direction.")
    valid &= in_grid & on_grid
    indices = (iy * 17 + ix).clamp(0, 186)
    height = safe_hit[..., 2] - (sensor_pos[:, 2:3] + reference_offset)
    height = torch.where(valid, height, torch.zeros_like(height))
    heights = torch.zeros(hit.shape[0], 187, device=hit.device, dtype=hit.dtype)
    counts = torch.zeros_like(heights)
    heights.scatter_add_(1, indices, height)
    counts.scatter_add_(1, indices, valid.to(hit.dtype))
    if (counts > 1).any():
        raise RuntimeError("Duplicate valid ray hit grid cells; verify sensor layout.")
    mask = counts > 0
    heights /= counts.clamp_min(1)
    return torch.cat((heights.reshape(-1, 1, 11, 17),
                      mask.to(hit.dtype).reshape(-1, 1, 11, 17)), dim=1)


class CycloTerrainPolicy:
    def __init__(self, env, device):
        self.env, self.u = env, env.unwrapped
        self.device = torch.device(device)
        self.n = int(self.u.num_envs)
        self.robot = self.u.scene["robot"]
        self.sensor = self.u.scene["cyclo_terrain_scan"]
        self.term = self.u.command_manager.get_term("base_velocity")
        self.model_path = Path(os.environ["CYCLO_TORCHSCRIPT"])
        cfg_path = Path(os.environ["CYCLO_SIM2REAL"])
        self.model = torch.jit.load(str(self.model_path), map_location="cpu").eval()
        cfg = yaml.safe_load(cfg_path.read_text())
        self.train_names = list(cfg["policy_joints"])
        if len(self.train_names) != 23:
            raise RuntimeError("Expected 23 training joint names")
        self.train_default = torch.tensor([cfg["joint_properties"][j]["default_position"] for j in self.train_names],
                                          device=self.device, dtype=torch.float32)
        self.train_scale = expand_param(cfg["actions"]["joint_pos"]["scale"], self.n, 23, self.device)
        self.train_offset = expand_param(cfg["actions"]["joint_pos"]["offset"], self.n, 23, self.device)
        if cfg["actions"]["joint_pos"]["clip"] is not None:
            raise RuntimeError("This adapter expects the original unclipped training action.")
        if abs(float(self.u.step_dt) - float(cfg["step_dt"])) > 1e-6:
            raise RuntimeError(f"Control dt mismatch: course={self.u.step_dt}, training={cfg['step_dt']}")
        expected_terms = ("base_ang_vel", "projected_gravity", "velocity_commands",
                          "joint_pos", "joint_vel", "actions")
        if list(cfg["observations"]) != list(expected_terms):
            raise RuntimeError("Unexpected training observation term order")
        for name, dim in zip(expected_terms, DIMS):
            term = cfg["observations"][name]
            if term["history_length"] != HISTORY or term["clip"] is not None or term["scale"] != [1.0] * dim:
                raise RuntimeError(f"Unexpected training observation configuration for {name}")

        # The RayCaster offset in env.yaml (ray launch height) need not equal its
        # reported data.pos_w offset. Require the original measured reference.
        self.ref_offset = float(os.environ["CYCLO_SENSOR_REFERENCE_Z_OFFSET"])
        if not torch.isfinite(torch.tensor(self.ref_offset)):
            raise RuntimeError("Non-finite sensor reference offset")
        self.layout = os.environ.get("CYCLO_HISTORY_LAYOUT", "term-major")
        if self.layout not in ("term-major", "frame-major"):
            raise ValueError("CYCLO_HISTORY_LAYOUT must be term-major or frame-major")

        robot_names = list(field(self.robot, "joint_names"))
        self.train_ids = torch.tensor(index_order(robot_names, self.train_names), device=self.device)
        body_name = os.getenv("CYCLO_TERRAIN_BODY", "torso_link")
        body_names = list(field(self.robot, "body_names"))
        self.body_id = index_order(body_names, [body_name])[0]

        # Use the real course action order and resolved per-joint scale/offset.
        am = self.u.action_manager
        names = list(field(am, "active_terms"))
        if len(names) != 1:
            raise RuntimeError(f"Expected one joint-position action term, got {names}")
        action_term = am.get_term(names[0])
        if "JointPosition" not in type(action_term).__name__:
            raise RuntimeError(f"Unexpected course action term {type(action_term).__name__}")
        ids = field(action_term, "target_ids", "_target_ids", "joint_ids", "_joint_ids")
        if isinstance(ids, slice):
            ids = list(range(len(robot_names)))[ids]
        elif isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        self.course_names = [robot_names[int(i)] for i in ids]
        if len(self.course_names) != 23 or set(self.course_names) != set(self.train_names):
            raise RuntimeError(f"Course action joints do not match training: {self.course_names}")
        self.course_from_train = torch.tensor(index_order(self.train_names, self.course_names), device=self.device)
        self.course_scale = expand_param(field(action_term, "scale", "_scale"), self.n, 23, self.device)
        self.course_offset = expand_param(field(action_term, "offset", "_offset"), self.n, 23, self.device)
        if not torch.isfinite(self.course_scale).all() or (self.course_scale.abs() < 1e-8).any():
            raise RuntimeError("Invalid course action scale")

        # Keep the same command limits for every evaluated checkpoint.
        ranges = cfg["commands"]["base_velocity"]["ranges"]
        self.cmd_lo = torch.tensor([ranges[k][0] for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z")], device=self.device)
        self.cmd_hi = torch.tensor([ranges[k][1] for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z")], device=self.device)

        self.history = torch.zeros(self.n, HISTORY, sum(DIMS), device=self.device)
        self.prev_action = torch.zeros(self.n, 23, device=self.device)
        self.new = torch.ones(self.n, dtype=torch.bool, device=self.device)
        self.first_call = True
        print(f"[cyclo] loaded {self.model_path}; dt={self.u.step_dt}; history={self.layout}")
        print(f"[cyclo] course action order: {self.course_names}")
        print(f"[cyclo] training reference height offset: {self.ref_offset} m")
        print("[cyclo] NOTE: command bounds use training sim2real.yaml; validate PD gains and wrapper clipping separately.")

    @torch.inference_mode()
    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.history[ids] = 0
        self.prev_action[ids] = 0
        self.new[ids] = True

    def clamp_commands(self, cmd):
        return cmd.clamp(self.cmd_lo, self.cmd_hi)

    def _frame(self):
        d = self.robot.data
        ang = field(d, "root_link_ang_vel_b", "root_ang_vel_b")
        gravity = field(d, "projected_gravity_b")
        cmd = self.term.vel_command_b.clamp(self.cmd_lo, self.cmd_hi)
        # Align both the course command term and the network command.
        self.term.vel_command_b[:] = cmd
        pos = d.joint_pos.index_select(-1, self.train_ids) - self.train_default
        vel = (d.joint_vel - d.default_joint_vel).index_select(-1, self.train_ids)
        return torch.cat((ang, gravity, cmd, pos, vel, self.prev_action), dim=-1)

    def _map(self):
        d = self.robot.data
        pos = field(d, "body_link_pos_w", "body_pos_w")[:, self.body_id]
        quat = field(d, "body_link_quat_w", "body_quat_w")[:, self.body_id]
        data = self.sensor.data
        return reconstruct_map(data.hit_pos_w, data.distances, pos,
                               yaw_from_wxyz(quat), self.ref_offset)

    @torch.inference_mode()
    def __call__(self, obs):
        # Read live robot state instead of relying on hard-coded slices of the
        # course's 80-D actor tensor (or stale observations after a respawn).
        frame = self._frame()
        if frame.shape != (self.n, 78) or not torch.isfinite(frame).all():
            raise RuntimeError("Invalid 78-D proprioceptive frame")
        self.history = torch.cat((self.history[:, 1:], frame[:, None, :]), dim=1)
        self.history[self.new] = frame[self.new, None, :]
        self.new[:] = False
        if self.layout == "term-major":
            proprio = torch.cat([x.flatten(1) for x in self.history.split(DIMS, dim=-1)], dim=-1)
        else:
            proprio = self.history.flatten(1)
        terrain = self._map()

        if os.getenv("CYCLO_DEBUG_GROUND") == "1":
            self.ground_step = getattr(self, "ground_step", 0) + 1

            if self.ground_step == 1 or self.ground_step % 50 == 0:
                from k1_course.course_cfg import CourseCfg, RoughProfile
                from scipy.interpolate import RegularGridInterpolator

                if not hasattr(self, "_ground_course"):
                    self._ground_course = CourseCfg()
                    profile = RoughProfile(self._ground_course)
                    self._rough_interp = RegularGridInterpolator(
                        (profile.ys, profile.xs),
                        profile.H,
                        bounds_error=False,
                        fill_value=0.0,
                    )

                c = self._ground_course

                torso = field(
                    self.robot.data,
                    "body_link_pos_w",
                    "body_pos_w",
                )[0, self.body_id]

                origin = self.u.scene.env_origins[0]

                x, y, z = (torso - origin).tolist()

                expected = c.ground_height(x, y)

                if (
                    c.rough_x0 <= x <= c.rough_x1
                    and abs(y) <= c.half_w
                ):
                    expected = float(
                        self._rough_interp([[y, x]])[0]
                    )

                if abs(x) <= c.half_w:
                    for hy in c.low_hurdles:
                        if abs(y - hy) <= c.hurdle_thickness / 2:
                            expected = max(
                                expected, c.low_hurdle_height
                            )

                    if abs(y - c.high_hurdle_y) <= c.hurdle_thickness / 2:
                        expected = max(
                            expected, c.high_hurdle_height
                        )

                valid = terrain[0, 1, 5, 8].item()

                if valid > 0.5:
                    relative = terrain[0, 0, 5, 8].item()
                    reconstructed = relative + z + self.ref_offset
                    error = reconstructed - expected

                    print(
                        f"[GroundCheck] xy=({x:.3f},{y:.3f}) "
                        f"sensor={z:.3f} "
                        f"map={relative:.3f} "
                        f"expected_ground={expected:.3f} "
                        f"sensed_ground={reconstructed:.3f} "
                        f"error={error:.4f} m"
                    )
                else:
                    print("[GroundCheck] Center ray invalid")

        if os.getenv("CYCLO_DEBUG_MAP") == "1":
            self.map_debug_step = getattr(self, "map_debug_step", 0) + 1

            if self.map_debug_step % 50 == 0:
                mask = terrain[0, 1] > 0.5
                h = terrain[0, 0][mask]

                if h.numel() > 0:
                    print(
                        f"[RayCaster] step={self.map_debug_step} "
                        f"min={h.min().item():.3f} "
                        f"max={h.max().item():.3f} "
                        f"std={h.std(unbiased=False).item():.3f} "
                        f"valid={mask.float().mean().item():.3f}"
                    )
        if self.first_call:
            ratio = terrain[:, 1].mean().item()
            print(f"[cyclo] proprio={tuple(proprio.shape)}, map={tuple(terrain.shape)}, "
                  f"height range={terrain[:, 0].min().item():.3f}..{terrain[:, 0].max().item():.3f}, valid={ratio:.3f}")
            if ratio < 0.90:
                raise RuntimeError("Initial map has <90% valid rays; check sensor and ray origin on flat spawn.")
            self.first_call = False

        raw = self.model(proprio.cpu(), terrain.cpu()).to(self.device)
        if raw.shape != (self.n, 23) or not torch.isfinite(raw).all():
            raise RuntimeError("Invalid Cyclo actor output")
        self.prev_action.copy_(raw)
        train_target = self.train_offset + self.train_scale * raw
        target = train_target.index_select(-1, self.course_from_train)
        return (target - self.course_offset) / self.course_scale


def make_policy(env, device):
    return CycloTerrainPolicy(env, device)
