# policies/

Put locomotion policy files here. Policy files are **not** part of the repository (`*.onnx` and `*.pt` are git-ignored).

| File | Used by |
|---|---|
| `k1_stairs.onnx` | default policy of `mission/scripts/run_course.py` (no `--onnx` given) |
| `k1_flat.onnx` | `tools/play_onnx.py --task flat`, `mission/examples/switch_policy.py` |
| anything else | pass it explicitly, e.g. `--onnx ../policies/my_actor.onnx` |

See "Bring your own policy" in the top-level README for the input/output format and all the ways to connect a policy.
