import os
import re
import yaml

from copy import deepcopy
from dataclasses import replace


def align_cyclo_robot_cfg(cfg):
    if os.getenv("CYCLO_ALIGN_ROBOT") != "1":
        return

    with open(os.environ["CYCLO_SIM2REAL"]) as f:
        train = yaml.safe_load(f)

    with open(os.environ["CYCLO_TRAIN_ENV_CFG"]) as f:
        train_env = yaml.load(f, Loader=yaml.BaseLoader)

    robot = deepcopy(cfg.scene.entities["robot"])

    joint_names = train["policy_joints"]
    joint_props = train["joint_properties"]

    train_z = float(
        train_env["scene"]["robot"]["init_state"]["pos"][2]
    )

    robot.init_state = replace(
        robot.init_state,
        pos=(
            robot.init_state.pos[0],
            robot.init_state.pos[1],
            train_z,
        ),
        joint_pos={
            name: float(joint_props[name]["default_position"])
            for name in joint_names
        },
    )

    actuators = []
    matched = []

    for actuator in robot.articulation.actuators:
        for name in joint_names:
            if any(
                re.fullmatch(pattern, name)
                for pattern in actuator.target_names_expr
            ):
                props = joint_props[name]

                actuators.append(
                    replace(
                        actuator,
                        target_names_expr=(name,),
                        stiffness=float(props["stiffness"]),
                        damping=float(props["damping"]),
                    )
                )

                matched.append(name)

                print(
                    f"[PD Align] {name}: "
                    f"Kp={props['stiffness']}, "
                    f"Kd={props['damping']}"
                )

    if (
        len(matched) != 23
        or len(set(matched)) != 23
        or set(matched) != set(joint_names)
    ):
        raise RuntimeError(
            "Actuator mapping does not cover exactly 23 joints."
        )

    robot.articulation = replace(
        robot.articulation,
        actuators=tuple(actuators),
    )

    cfg.scene.entities["robot"] = robot

    print("[PD Align] All 23 joints matched.")
    print(f"[PD Align] Initial base height: {train_z} m")
    print("[PD Align] Training default pose applied.")
