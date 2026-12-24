<h1 align="center">pose-refinement</h1>

<p align="center">Finds exactly where a board is, from a handful of ordinary photos and no markers.</p>

<p align="center">
  <img src="docs/media/fit.webp" width="100%" alt="Orange outlines of holes jump onto a photo of a clear board in five rounds and turn green when they fit">
  <br><sub>The real fit of one photo, step by step. The first guess is 6.6 mm off on average, five rounds later the outlines have settled.</sub>
</p>

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/numbers_dark.svg">
  <img src="docs/media/numbers_light.svg" width="100%" alt="0.208 mm at the board corner, 0.012 degrees rotation, 12 to 15 photos, no markers">
</picture>
</p>

<p align="center">
  <a href="#how-it-works"><b>How it works</b></a> &nbsp;·&nbsp;
  <a href="#precision"><b>Precision</b></a> &nbsp;·&nbsp;
  <a href="#quick-start"><b>Quick start</b></a> &nbsp;·&nbsp;
  <a href="#documentation"><b>Documentation</b></a> &nbsp;·&nbsp;
  <a href="https://github.com/taliyuh/precise-manipulation"><b>All repositories</b></a>
</p>

These are the eyes of [precise-manipulation](https://github.com/taliyuh/precise-manipulation). The robot in [franka-ws](https://github.com/taliyuh/franka-ws) uses it to know where to start feeling for a hole.

## How it works

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/steps_dark.svg">
  <img src="docs/media/steps_light.svg" width="100%" alt="Photos, first guess, outline fit for each photo, one shared camera model, one board position">
</picture>
</p>

The board's 3D model says what its holes look like. The program moves that model until every outline lies on the edges in the photo, then does the same for all photos at once.

### Many photos, one answer

<p align="center">
  <img src="docs/media/views.webp" width="100%" alt="Photos of a clear board from several directions, with the outlines of its holes traced in green">
  <br><sub>The outlines fitted from every side. Only one board position explains all the photos together.</sub>
</p>

### How a flat board shows its tilt

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/rims_dark.svg">
  <img src="docs/media/rims_light.svg" width="100%" alt="The top and floor outlines of a hole are centred when seen straight on and slide apart when the board is tilted">
</picture>
</p>

## Precision

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/precision_dark.svg">
  <img src="docs/media/precision_light.svg" width="100%" alt="Two halves of the photos disagree by 0.360 mm when photos are averaged and by 0.208 mm when they are fitted together">
</picture>
</p>

| | Precision |
|---|---|
| sideways | 0.055 mm |
| height | 0.095 mm |
| rotation | 0.012° |
| tilt | 0.061° |
| **board corner, in the robot's frame** | **0.208 mm** |

Measured by splitting the photos into two halves, fitting each half on its own and comparing. This shows how well the result repeats. It cannot show an error that both halves share.

## Quick start

Python 3.12, no GPU.

```bash
git clone https://github.com/taliyuh/pose-refinement && cd pose-refinement
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Put 12 to 15 photos of the board, with the robot's joint angles, in `images/images_depth/pose_4/` ([how to take them](docs/USAGE.md#1-take-photos)), then:

```bash
./run_pipeline.sh --pose 4      # 30 to 60 min, picks up where it stopped
```

The board's position lands in `boardpose/out/board_pose_4.json`. The included calibration belongs to our reference arm, so [calibrate for your robot](docs/USAGE.md#calibrating-for-your-robot) before you trust the numbers.

## Documentation

| I want to… | Go to |
|---|---|
| take photos, run it, fix problems | [docs/USAGE.md](docs/USAGE.md) |
| use another arm or camera | [Calibrating for your robot](docs/USAGE.md#calibrating-for-your-robot) |
| know why it works, and what did not | [docs/METHOD.md](docs/METHOD.md) |
| use fixed cameras instead of a wrist camera | [docs/ROBOT_BOARD_PIPELINE.md](docs/ROBOT_BOARD_PIPELINE.md) |
| see how the robot pipeline calls it | [franka-ws: `locate`](https://github.com/taliyuh/franka-ws/blob/noetic/pipeline/DETAILS.md#locate) |

## Limits

- Made for one board: the outlines come from `nist_atb_m1.stl`. Another flat part with clear edges needs its own model.
- The first guess uses a depth image. The fit itself does not.
- Overexposed edges cannot be fitted. [Lighting tips](docs/USAGE.md#1-take-photos).
