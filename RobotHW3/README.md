# Basketball Ball Trajectory with SAM3

This repository extracts frame-level basketball trajectories from HENU MultiSubjects videos with SAM3 video segmentation, then appends ball columns to the original human skeleton keypoint CSV files.

The main output is CSV, not rendered videos. Videos and other large dataset artifacts are intentionally ignored by git; fetch them from Hugging Face when you need to run the pipeline.

![SAM3 ball tracking overlay](docs/assets/tracking_overlay_sample.jpg)

Sample video: [tracking_overlay_sample.mp4](docs/assets/tracking_overlay_sample.mp4)

## What This Repo Does

Given a video such as:

```text
data/henu/extracted/Subjects1000/subjects1000/1/d/1_d_1.mp4
```

and its skeleton keypoint CSV:

```text
data/henu/extracted/key_points_csv/key_points_csv/1/1_d_1.csv
```

the pipeline creates:

```text
outputs/sam3_ball_trajectory/1/d/1_d_1.csv
data/henu/withbasketball/1/1_d_1.csv
```

The first CSV stores the SAM3-derived ball trajectory. The second CSV mirrors the original keypoint CSV and appends ball columns at the end.

## Data Sources

HENU MultiSubjects dataset:

```text
https://huggingface.co/datasets/Henu-Software/Henu-MultiSubjects
```

The dataset page describes the action labels as:

```text
d: dribble
p: lay up
s: shoot
```

The dataset is gated on Hugging Face, so you need to log in and accept the dataset access conditions before download.

SAM3 video segmentation reference Space:

```text
https://huggingface.co/spaces/merve/SAM3-video-segmentation
```

That Space is useful as a full Gradio reference app. The scripts in this repository currently call an importable `sam3` Python package through:

```python
from sam3.model_builder import build_sam3_video_predictor
```

So the tested local layout keeps the SAM3 package under:

```text
third_party/sam3/
```

`third_party/` is ignored by git. Clone/install SAM3 locally instead of committing it.

## Folder Terms

```text
Robot Learning/
  dribble_hoi/
    scripts/
      sam3_ball_trajectory.py            # core SAM3 video -> ball CSV extractor
      sam3_ball_trajectory_manifest.py   # manifest/chunk runner for many videos
      append_ball_to_keypoints.py        # append ball columns to HENU keypoint CSVs
      overlay_ball_skeleton.py           # render ball + skeleton overlay for QA
      build_smoke_3d_viewer.py           # build JSON for the optional Three.js viewer
      validate_withbasketball.py         # validate output counts and row alignment
      prepare_henu.py                    # download/extract helper for HENU archives

  data/
    henu/
      extracted/
        Subjects1000/subjects1000/       # source videos, ignored by git
          <subject>/<action>/<video>.mp4
        key_points_csv/key_points_csv/    # original skeleton CSVs
          <subject>/<video>.csv
      withbasketball/                    # final keypoint CSVs with appended ball columns

  docs/assets/                           # one README image and one README video
  outputs/                               # generated trajectories, overlays, logs; ignored by git
  third_party/                           # local external clones; ignored by git
```

Naming convention:

```text
<subject>/<action>/<subject>_<action>_<index>.mp4
1/d/1_d_1.mp4
988/d/988_d_2.mp4
```

Frame convention:

```text
keypoint CSV Frame - 1 == video frame_idx == ball CSV frame_idx
```

The original keypoint CSV `Frame` column is 1-indexed. The SAM3 trajectory CSV uses 0-indexed `frame_idx`.

## Git Policy

The `.gitignore` is set up for GitHub:

- Ignore video, archive, pickle, spreadsheet, image dataset files.
- Ignore `third_party/`, local venvs, logs, and generated outputs.
- Keep CSV files trackable.
- Keep only `docs/assets/tracking_overlay_sample.jpg` and `docs/assets/tracking_overlay_sample.mp4` as README media.

The full keypoint CSV tree is large. If you plan to push all CSVs, consider Git LFS:

```bash
git lfs install
git lfs track "data/**/*.csv"
git lfs track "docs/assets/*.mp4"
git add .gitattributes
```

## Local Environment Setup

This section assumes a local machine with an NVIDIA GPU. No Slurm or `sbatch` is required.

Create a Python 3.12 environment:

```bash
conda create -n basketball_robot python=3.12 -y
conda activate basketball_robot

python -m pip install -U pip setuptools wheel
python -m pip install -U huggingface_hub hf_xet
```

Install PyTorch. Pick the CUDA wheel that matches your machine. Example for CUDA 12.8:

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

Install this repo:

```bash
cd "Robot Learning"
python -m pip install -e .
```

Clone the SAM3 video segmentation reference app:

```bash
mkdir -p third_party
git clone https://huggingface.co/spaces/merve/SAM3-video-segmentation third_party/SAM3-video-segmentation
```

Install an importable SAM3 package under `third_party/sam3`. The tested workspace used the `facebookresearch/sam3` source tree:

```bash
git clone https://github.com/facebookresearch/sam3.git third_party/sam3
python -m pip install -e third_party/sam3
```

SAM3 weights/config are loaded from the Hugging Face model repo `facebook/sam3` by the SAM3 package. If access is gated in your environment, authenticate first with `huggingface-cli login`.

Log in to Hugging Face. Do not commit tokens.

```bash
huggingface-cli login
```

Verify the environment:

```bash
python - <<'PY'
import torch
from sam3.model_builder import build_sam3_video_predictor

print("torch:", torch.__version__)
print("cuda:", torch.cuda.is_available())
print("device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
print("sam3 import: ok")
PY
```

## Download HENU Data

Install a RAR extractor first. Examples:

```bash
# Ubuntu/Debian
sudo apt-get update
sudo apt-get install -y p7zip-full unrar

# macOS
brew install unar
```

Download and extract the HENU archives:

```bash
python -m dribble_hoi.scripts.prepare_henu \
  --download \
  --extract \
  --raw-dir data/henu/raw \
  --extract-dir data/henu/extracted
```

Expected important paths after extraction:

```text
data/henu/extracted/Subjects1000/subjects1000/
data/henu/extracted/key_points_csv/key_points_csv/
```

You can also download manually from:

```text
https://huggingface.co/datasets/Henu-Software/Henu-MultiSubjects
```

## Smoke Test: One Video to Ball CSV

Run one video before launching the full dataset:

```bash
python -m dribble_hoi.scripts.sam3_ball_trajectory \
  --input-root data/henu/extracted/Subjects1000/subjects1000/1/d \
  --output-root outputs/sam3_ball_trajectory_smoke/1/d \
  --prompt "basketball" \
  --max-videos 1 \
  --overwrite
```

Check the CSV:

```bash
find outputs/sam3_ball_trajectory_smoke -type f -name "*.csv" -print
head -5 outputs/sam3_ball_trajectory_smoke/1/d/1_d_1.csv
```

Ball trajectory CSV columns:

```text
video
frame_idx
timestamp
obj_id
cx_2d
cy_2d
radius_px
area_px
visible_fraction
sam_score
selection_score
bbox_x
bbox_y
bbox_w
bbox_h
roundness
center_method
visibility
```

`visibility` values:

```text
visible              # mask is sufficiently visible
partial_occlusion    # mask area shrank, likely partial occlusion
invisible_predicted  # no valid mask; constant-velocity tracker prediction only
```

## Full Local Run: All Videos

For a single local GPU, the simplest full run is sequential:

```bash
python -m dribble_hoi.scripts.sam3_ball_trajectory \
  --input-root data/henu/extracted/Subjects1000/subjects1000 \
  --output-root outputs/sam3_ball_trajectory \
  --prompt "basketball"
```

This processes all videos under `Subjects1000`. It can take a long time. The script skips existing CSVs unless `--overwrite` is passed.

Expected output layout:

```text
outputs/sam3_ball_trajectory/
  1/
    d/1_d_1.csv
    p/1_p_1.csv
    s/1_s_1.csv
  988/
    d/988_d_1.csv
    d/988_d_2.csv
```

Count progress:

```bash
find outputs/sam3_ball_trajectory -type f -name "*.csv" | wc -l
find data/henu/extracted/Subjects1000/subjects1000 -type f -name "*.mp4" | wc -l
```

## Chunked Local Run

If you want restartable chunks without Slurm, create a manifest:

```bash
mkdir -p outputs/sam3_ball_trajectory_all/manifest
python - <<'PY'
from pathlib import Path

video_root = Path("data/henu/extracted/Subjects1000/subjects1000")
manifest = Path("outputs/sam3_ball_trajectory_all/manifest/videos.txt")
videos = sorted(p.relative_to(video_root) for p in video_root.rglob("*.mp4"))
manifest.write_text("\n".join(str(p).replace("\\", "/") for p in videos) + "\n")
print("videos:", len(videos))
print("manifest:", manifest)
PY
```

Run one chunk:

```bash
python -m dribble_hoi.scripts.sam3_ball_trajectory_manifest \
  --manifest outputs/sam3_ball_trajectory_all/manifest/videos.txt \
  --input-root data/henu/extracted/Subjects1000/subjects1000 \
  --output-root outputs/sam3_ball_trajectory_all \
  --task-index 0 \
  --task-count 8 \
  --prompt "basketball"
```

Run all 8 chunks one after another on one GPU:

```bash
for i in $(seq 0 7); do
  python -m dribble_hoi.scripts.sam3_ball_trajectory_manifest \
    --manifest outputs/sam3_ball_trajectory_all/manifest/videos.txt \
    --input-root data/henu/extracted/Subjects1000/subjects1000 \
    --output-root outputs/sam3_ball_trajectory_all \
    --task-index "$i" \
    --task-count 8 \
    --prompt "basketball"
done
```

Manifest output layout:

```text
outputs/sam3_ball_trajectory_all/
  1/1_d_1.csv
  1/1_p_1.csv
  988/988_d_1.csv
```

Both output layouts are supported by the merge script.

## Append Ball Columns to Keypoint CSV

After ball trajectory CSVs exist, append ball columns to the original HENU keypoint CSV files:

```bash
python -m dribble_hoi.scripts.append_ball_to_keypoints \
  --manifest outputs/sam3_ball_trajectory_all/manifest/videos.txt \
  --video-root data/henu/extracted/Subjects1000/subjects1000 \
  --keypoint-root data/henu/extracted/key_points_csv/key_points_csv \
  --ball-root outputs/sam3_ball_trajectory_all \
  --output-root data/henu/withbasketball \
  --task-index 0 \
  --task-count 1 \
  --keypoint-frame-offset 1
```

Final CSV layout:

```text
data/henu/withbasketball/
  1/1_d_1.csv
  1/1_p_1.csv
  988/988_d_1.csv
```

Appended ball columns:

```text
Ball_X
Ball_Y
Ball_Z
Ball_X_px
Ball_Y_px
Ball_Radius_px
Ball_Area_px
Ball_Visible_Fraction
Ball_Visibility
Ball_Center_Method
Ball_Frame_Idx
Ball_Timestamp
Ball_SAM_Score
Ball_Selection_Score
Ball_BBox_X_px
Ball_BBox_Y_px
Ball_BBox_W_px
Ball_BBox_H_px
Ball_Z_Method
```

Important: `Ball_X` and `Ball_Y` are normalized image coordinates, matching the original keypoint CSV coordinate scale. `Ball_Z` is not calibrated metric depth. It is a per-video relative proxy derived from apparent ball radius; larger values mean the ball appears closer.

## Validate Outputs

Validate missing files and row alignment:

```bash
python -m dribble_hoi.scripts.validate_withbasketball \
  --manifest outputs/sam3_ball_trajectory_all/manifest/videos.txt \
  --keypoint-root data/henu/extracted/key_points_csv/key_points_csv \
  --ball-root outputs/sam3_ball_trajectory_all \
  --output-root data/henu/withbasketball \
  --report outputs/sam3_ball_trajectory_all/validation_report.txt \
  --fail-on-error
```

Read the report:

```bash
cat outputs/sam3_ball_trajectory_all/validation_report.txt
```

## Render a QA Overlay Video

Overlay ball trajectory and skeleton keypoints on one video:

```bash
python -m dribble_hoi.scripts.overlay_ball_skeleton \
  --video data/henu/extracted/Subjects1000/subjects1000/1/d/1_d_1.mp4 \
  --ball-csv outputs/sam3_ball_trajectory_all/1/1_d_1.csv \
  --keypoints-csv data/henu/extracted/key_points_csv/key_points_csv/1/1_d_1.csv \
  --output outputs/qa_overlay/1_d_1_pointcloud_overlay.mp4 \
  --thumb-dir outputs/qa_overlay/thumbs \
  --trail-length 45 \
  --keypoint-frame-offset 1
```

Use this for a small number of videos only. The main pipeline is CSV-first.

## Optional 3D Viewer

The 3D viewer is a visualization helper, not physical 3D reconstruction. It uses skeleton `Z` and ball radius proxy depth.

```bash
python -m dribble_hoi.scripts.build_smoke_3d_viewer \
  --video data/henu/extracted/Subjects1000/subjects1000/1/d/1_d_1.mp4 \
  --overlay-video outputs/qa_overlay/1_d_1_pointcloud_overlay.mp4 \
  --ball-csv outputs/sam3_ball_trajectory_all/1/1_d_1.csv \
  --keypoints-csv data/henu/extracted/key_points_csv/key_points_csv/1/1_d_1.csv \
  --output outputs/sam3_ball_trajectory_3d_viewer/data.json \
  --keypoint-frame-offset 1

python -m http.server 8765
```

Open:

```text
http://127.0.0.1:8765/outputs/sam3_ball_trajectory_3d_viewer/index.html
```

If you deleted generated outputs, recreate `index.html` or copy the viewer template before serving.

## Occlusion Strategy

SAM3 masks can shrink when the ball is partially hidden. A raw mask centroid is often biased toward the visible crescent, so the trajectory extractor uses:

```text
1. Extract SAM3 binary masks for the text prompt "basketball".
2. Filter implausible candidates by area and shape.
3. Fit a circle to the selected contour when stable.
4. Fall back to mask centroid when circle fit is unstable.
5. Maintain a constant-velocity tracker.
6. Estimate visible_fraction from current area vs expected area.
7. Lower measurement update weight during partial occlusion.
8. Use prediction-only rows when no valid mask is available.
```

`invisible_predicted` rows are useful for visualization and short-gap continuity. Do not treat them as hard observations in later physics fitting.

## Useful Commands

Show script help:

```bash
python -m dribble_hoi.scripts.sam3_ball_trajectory --help
python -m dribble_hoi.scripts.append_ball_to_keypoints --help
python -m dribble_hoi.scripts.overlay_ball_skeleton --help
```

Summarize visibility labels:

```bash
python - <<'PY'
from pathlib import Path
from collections import Counter
import csv

counts = Counter()
for path in Path("outputs/sam3_ball_trajectory_all").rglob("*.csv"):
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            counts[row.get("visibility", "")] += 1
print(counts)
PY
```

Find likely occlusion frames for one trajectory:

```bash
python - <<'PY'
import csv
from pathlib import Path

path = Path("outputs/sam3_ball_trajectory_all/988/988_d_2.csv")
with path.open(newline="") as f:
    rows = list(csv.DictReader(f))
frames = [
    int(row["frame_idx"])
    for row in rows
    if row.get("visibility") in {"partial_occlusion", "invisible_predicted"}
]
print(frames)
PY
```

## Upload to GitHub

Initialize and push after reviewing `git status`:

```bash
git init
git add .
git status --short
git commit -m "Add SAM3 basketball trajectory pipeline"
git branch -M main
git remote add origin git@github.com:<your-user>/<your-repo>.git
git push -u origin main
```

Before pushing, confirm no large videos or local credentials are staged:

```bash
git status --short
git diff --cached --stat
git ls-files | grep -E '\\.(mp4|mov|avi|mkv|rar|zip|pkl|xlsx)$' || true
git ls-files | grep -E '(HF_TOKEN|\\.env|token)' || true
```

## Notes

- SAM3 produces 2D segmentation. It does not directly produce calibrated 3D ball position.
- `Ball_Z` in this repository is a relative proxy from ball size, not camera-calibrated depth.
- If the prompt frame does not contain the ball, rerun that video with a better `--prompt-frame`.
- Slurm/`sbatch` helpers are not required for this repository. The documented workflow is local-first.
