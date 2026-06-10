# Basketball MJCF Test Harness

Small Python venv workflow for inspecting a SkillMimic-style humanoid MJCF file before using it in MuJoCo/Gymnasium experiments.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`mujoco` is optional. Install it only when you want the actual MuJoCo load/step smoke test:

```bash
python -m pip install -r requirements-mujoco.txt
```

## Run

```bash
python scripts/check_mjcf.py path/to/mocap_humanoid.xml
```

With a SkillMimic YAML config:

```bash
python scripts/check_mjcf.py path/to/mocap_humanoid.xml --config path/to/skillmimic.yaml
```

The script reports:

- body, joint, geom, and actuator counts
- joint/geom/contact-dimension summaries
- obvious hand/finger and foot/toe geometry counts
- empty XML attributes such as `density=""`
- duplicate names
- actuator target sanity checks
- optional YAML body-name cross-checks
- optional MuJoCo load and step smoke test when `mujoco` is installed
