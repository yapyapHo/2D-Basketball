# Running SkillMimic in Isaac Gym

SkillMimic is designed for Isaac Gym Preview 4, not MuJoCo/Gymnasium. Use a Linux machine with an NVIDIA GPU and CUDA. A Mac/Apple Silicon machine can edit files and inspect XML, but it is not the right runtime for Isaac Gym Preview 4.

## Environment

```bash
cd SkillMimic
conda env create -f environment.yml
conda activate skillmimic
```

Install Isaac Gym Preview 4 separately:

```bash
tar -xzvf /path/to/IsaacGym_Preview_4_Package.tar.gz -C /target/path
cd /target/path/isaacgym/python
pip install -e .
```

Check Isaac Gym:

```bash
cd /target/path/isaacgym/python/examples
python joint_monkey.py
```

## Smoke Tests

From the repository root:

```bash
scripts/isaacgym_smoke.sh --isaacgym /target/path/isaacgym --mode joint
scripts/isaacgym_smoke.sh --isaacgym /target/path/isaacgym --mode test
scripts/isaacgym_smoke.sh --isaacgym /target/path/isaacgym --mode train
```

`test` runs the pretrained SkillMimic policy headlessly with 1 environment. `train` runs a tiny 1-iteration headless training smoke test.

The original config uses:

```yaml
assetFileName: "mjcf/mocap_humanoid.xml"
```

If you want to try the hand-collision variant, edit `SkillMimic/skillmimic/data/cfg/skillmimic.yaml`:

```yaml
assetFileName: "mjcf/mocap_humanoid_boxhand.xml"
```
