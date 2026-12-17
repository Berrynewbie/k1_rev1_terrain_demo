# K1 Rev1 지형 적응형 보행 — 강화학습 텀프로젝트 시연

ROBOTIS K1 Rev1의 지형 정보를 Multi-scale CNN으로 인코딩하는 PPO 보행 정책입니다. Isaac Lab에서 학습하고, 수업에서 배포한 MuJoCo/MJLab 레퍼런스 코스에 이식했습니다.

**이 저장소는 시연(추론) 전용입니다. 추가 학습, Isaac Sim 설치, Docker 컨테이너, 모델 재변환은 필요하지 않습니다.** 학습한 Model V3(Iteration 7400)의 검증된 TorchScript 파일과 Sim-to-Sim 설정이 포함되어 있습니다.

## 1. 빠른 실행

Ubuntu 데스크톱 터미널에서 아래 순서대로 실행합니다. NVIDIA 드라이버가 정상 설치되어 있고 인터넷 연결이 가능해야 합니다. 최초 설치 시 PyTorch 및 CUDA 관련 패키지 다운로드가 있으므로 발표 전 준비해 주세요.

Git 또는 curl이 설치되어 있지 않은 경우에만 관리자 권한으로 `sudo apt update && sudo apt install -y git curl ca-certificates`를 실행합니다.

```bash
# uv 설치 (이미 설치되어 있다면 생략)
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# 프로젝트 다운로드
git clone https://github.com/Berrynewbie/k1_rev1_terrain_demo.git
cd k1_rev1_terrain_demo

# Python 3.11 가상환경 및 고정 의존성 설치
bash setup.sh

# 환경 활성화 (activate.sh는 mission/ 디렉터리로 이동함)
source activate.sh
cd ..

# 수동 시연 (GUI)
./run_demo.sh teleop
```

자동 주행은 동일한 프로젝트 최상위 디렉터리에서 실행합니다.

```bash
./run_demo.sh auto
```

> 시뮬레이터 창의 `Sim: PAUSED` 표시를 확인한 뒤, **MuJoCo 뷰어 창에 포커스를 둔 상태에서 Space**를 눌러 시뮬레이션을 시작합니다. 수동 이동 명령은 별도의 **K1 Teleop** 창에 포커스를 둔 뒤 입력합니다.

## 2. 실행 환경 및 GPU 호환성

| 항목 | 검증한 개발 환경 |
|---|---|
| OS | Ubuntu 24.04 |
| Python | 3.11.18 |
| PyTorch | 2.15.0+cu132 |
| CUDA runtime | 13.2 |
| MJLab | 1.2.0 |
| MuJoCo | 3.5.0 |
| mujoco-warp | 3.5.0 |
| Warp | 1.12.0 |
| GPU | NVIDIA RTX 5060 Ti |
| 가상환경 | uv / .venv |

수업 시연용 노트북은 Ubuntu 24.04 / RTX 3060입니다. 개발 PC에서는 새 가상환경의 설치, CUDA 사용 및 자동/수동 주행 실행까지 검증했습니다. **RTX 3060 노트북의 실제 실행은 아직 검증하지 않았습니다.**

CUDA 13.x의 minor-version compatibility 기준 NVIDIA 드라이버는 R580 이상입니다. CUDA 13.2에 대응하는 드라이버 브랜치는 R595이며, Warp의 JIT 사용까지 고려하면 호환성 검증이 필요합니다. 기존 드라이버가 오래되었거나 CUDA 오류가 발생하는 경우 임의로 Torch/MJLab 버전을 변경하지 말고 담당자와 드라이버 및 실행 환경을 확인해 주세요.

- NVIDIA CUDA compatibility: https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html
- NVIDIA CUDA Toolkit release notes: https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/

### 설치 및 GPU 확인

설치하기 전:

```bash
nvidia-smi
```

설치한 후에는 프로젝트 최상위 디렉터리에서 다음 명령을 실행합니다.

```bash
.venv/bin/python - <<'PY'
import torch
import mujoco
import mjlab
import tkinter

print("PyTorch:", torch.__version__)
print("CUDA runtime:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
assert torch.cuda.is_available(), "CUDA GPU not available"

print("GPU:", torch.cuda.get_device_name(0))
print("Compute capability:", torch.cuda.get_device_capability(0))

# 실제 CUDA 연산까지 점검
x = torch.ones(16, device="cuda:0")
assert x.sum().item() == 16
print("[PASS] CUDA execution and simulator imports")
PY
```

추가로 모델 파일의 무결성을 확인할 수 있습니다.

```bash
sha256sum models/actor_1216_7400_verified.ts
```

검증한 모델의 SHA-256:

```text
5836ac9f566371a017460b150faef46a5a290124ab76d3aa0b24eee3be158970
```

## 3. 설치 방식

`setup.sh`는 uv를 이용해 Python 3.11의 `.venv`를 생성하고, `requirements.lock.txt`에 지정된 의존성을 설치합니다. 다음 로컬 패키지도 동일하게 설치됩니다.

- `third_party/cyclo_mjlab`
- `third_party/cyclo_mjlab_locomotion`
- `mission`

저장소 최상위에 `pyproject.toml`이 없으므로 `uv sync` 대신 **`bash setup.sh`**를 사용합니다. 기존에 사용 중인 다른 가상환경을 복사할 필요는 없습니다.

`activate.sh`는 Conda 환경과 기존 PYTHONPATH의 영향을 제거하고 EGL 렌더링 환경을 설정한 뒤 `mission/`으로 이동합니다. `run_demo.sh`는 프로젝트 최상위에서 실행하세요.

## 4. 자동 주행 및 수동 조작

| 시연 모드 | 실행 명령 | 동작 |
|---|---|---|
| 자동 주행 | `./run_demo.sh auto` | 레퍼런스 경로 추종, 낙상 시 DNF 판정 |
| 수동 주행 | `./run_demo.sh teleop` | 키보드 속도 명령 입력, R 키로 수동 리스폰 |

수동 조작 시 별도 K1 Teleop 창에서 키를 입력합니다.

| 키 | 동작 |
|---|---|
| W / ↑ | 전진 |
| A / D | 좌우 이동 |
| Q / E, ← / → | 좌우 회전 |
| Shift | 빠른 전진 |
| Space | 정지 |
| R | 리스폰 (수동 조작 모드) |

MuJoCo 뷰어 창의 Space는 시뮬레이션 일시 정지/재개이며, Teleop 창의 Space는 속도 명령 정지입니다. 조작 시 창의 포커스를 확인해 주세요.

시연을 끝낼 때는 뷰어를 닫거나 실행 터미널에서 Ctrl+C를 입력합니다.

### 결과 파일

- 자동 주행: `mission/logs/auto_result.csv`
- 수동 주행: `mission/logs/teleop_result.csv`

## 5. 시연 시 적용되는 모델 및 설정

다음 파일들은 실행에 필수입니다.

| 파일 | 역할 |
|---|---|
| `models/actor_1216_7400_verified.ts` | 최종 CNN+PPO Actor |
| `configs/cyclo_1216_env.yaml` | 관절 초기 자세 및 학습 환경 제어 설정 |
| `configs/cyclo_1216_sim2real.yaml` | 관절 순서와 제어 명령 매핑 설정 |
| `mission/src/k1_course/terrain_policy.py` | TorchScript 추론 및 지형 관측 변환 |
| `mission/src/k1_course/cyclo_robot_cfg.py` | 학습 환경의 로봇 설정 반영 |
| `run_demo.sh` | 실행 환경 및 모델 경로 자동 설정 |
| `setup.sh`, `requirements.lock.txt` | 독립 가상환경 설치 |

실행 스크립트에서 다음 설정을 자동으로 반영합니다.

- 학습한 Model V3(7400 Iteration)
- Proprioception: 390D, history layout: term-major
- Terrain map: 2 × 11 × 17 (Height Map + Validity Mask)
- Terrain embedding: 128D
- Action: 23D
- Sensor reference Z offset: 0.0 m
- 학습 초기 자세 및 PD Gain을 반영하는 Sim-to-Sim 설정 활성화

절대 경로를 등록하거나 학습 환경의 Docker 파일을 추가로 복사할 필요가 없습니다. 모델 및 설정 파일을 이동하거나 이름을 변경하지 마세요.

## 6. 문제 해결

| 증상 | 확인 방법 |
|---|---|
| `.venv/bin/activate: No such file` | 프로젝트 루트에서 `bash setup.sh` 실행 |
| `uv: command not found` | uv 설치 후 `export PATH="$HOME/.local/bin:$PATH"` |
| `No pyproject.toml found` | `uv sync`가 아니라 `bash setup.sh` 실행 |
| `CYCLO_TRAIN_ENV_CFG` 오류 | `run_demo.sh`로 실행했는지, `configs/cyclo_1216_env.yaml`이 있는지 확인 |
| CUDA 또는 Warp 오류 | `nvidia-smi`, 2절의 CUDA 실제 연산 테스트, 드라이버 호환성 확인 |
| 뷰어가 멈춰 있음 | MuJoCo 뷰어에 포커스를 둔 후 Space |
| 키보드 조작이 되지 않음 | K1 Teleop 창에 포커스가 있는지 확인 |
| GUI 관련 import 오류 | 데스크톱 세션에서 실행하고 Tk/GLFW/OpenGL 렌더링 환경 확인 |

시연 전에 자동 모드와 수동 모드를 각각 한 번씩 실행하여 초기화와 키보드 입력을 확인해 주세요.

## 7. 프로젝트 결과 및 한계

학습 환경에서는 지형 난이도 승급 정체를 완화하고 일부 지형의 학습 후반부 실패율을 감소시켰습니다. 레퍼런스 코스 평가에서는 자동 주행과 수동 조작 모두 전체 코스 완주에 실패했습니다. 따라서 시연 환경의 정상적인 실행과 미션 성공 여부는 구분합니다.

## 8. 기반 프로젝트

수업 제공 레퍼런스 코스 저장소: https://github.com/lab-dream/kw_rl_termprj_2026

기존 환경의 상세 설명과 라이선스는 이 저장소의 원본 README 백업(`README.upstream.md`, 포함된 경우) 및 기존 프로젝트 파일을 참고해 주세요.

uv 설치 안내: https://docs.astral.sh/uv/getting-started/installation/
