# third_party

Upstream code the course is built on, vendored at the tested versions.

| Directory | What it is | May I modify it? |
|---|---|---|
| `cyclo_mjlab/` | ROBOTIS framework on top of mjlab: K1 Rev.1 robot model (`source/assets/robots/robotis_k1/`, meshes in `third_party/ai_sapiens/`), base velocity and mimic tasks, PPO configs, train/play scripts | **No.** The robot model must be identical for every team. Build on it from your own package instead. |
| `cyclo_mjlab_locomotion/` | Velocity tasks for K1 (flat A123 and stairs). The pretrained policies in `../policies/` were trained with these tasks. | Yes, but prefer copying a task into your own package and registering it under a new task id, so the reference tasks stay reproducible. |

Policy files (`*.onnx`, `*.pt`) are not included. This also covers the ROBOTIS example deployment policies that upstream ships under `cyclo_mjlab/third_party/ai_sapiens/ai_sapiens_sim2real/assets/k1/*/exported/`; the ROS sim2real package itself is kept as is.

Licenses: see `LICENSE`, `NOTICE` and `THIRD_PARTY_LICENSES.md` in each directory.
