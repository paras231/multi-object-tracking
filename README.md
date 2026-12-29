# Multi-Object Tracking

Detects objects in a video and gives each one an ID that stays the same from
frame to frame. The tracker is a from-scratch implementation of
[ByteTrack](https://arxiv.org/abs/2110.06864), with two optional additions:

- **ReID** (`--reid`): people who leave and come back can get their old ID back.
- **Camera motion compensation** (`--cmc`): tracking keeps working when the
  camera pans, zooms or shakes.

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Python 3.10+.

```bash
# People, static camera
uv run --extra video track_video.py video.mp4 --classes 0

# Recognise returning people
uv run --extra video track_video.py video.mp4 --classes 0 --reid

# Moving camera and small players, 6 seconds starting at 1:15
uv run --extra video track_video.py football.mp4 --classes 0 --cmc --imgsz 960 --start 75 --duration 6
```

Results go to `outputs/`. Model weights are downloaded on first use. PyTorch is
the CPU build; `pyproject.toml` says what to remove to get the CUDA build.

## Architecture

```mermaid
flowchart TD
    V[Video frame] --> D[YOLO26 detector]
    D -->|boxes + scores| B[ByteTrack]
    V -.-> C[Camera motion<br/>--cmc]
    D -.->|areas to ignore| C
    C -.->|2x3 motion matrix| B
    B -->|tracks| O[Draw IDs, write video]
    B -.->|tracks| R[ReID + gallery<br/>--reid]
    V -.->|person crops| R
    R -.->|person IDs| O
```

Dotted lines are optional. Each stage only passes plain arrays or tracks to the
next, so one can be replaced without touching the others: the tracker does not
know which detector is used, and the ReID layer accepts any function that turns
crops into vectors.

### What happens in each frame

1. **Detect.** YOLO returns boxes with scores, including weak ones down to 0.1.
2. **Estimate camera motion** (`--cmc`). Background points are followed from the
   previous frame to find the shift, rotation and zoom.
3. **Predict.** A Kalman filter predicts where each track should be now, and the
   camera motion is applied to that prediction.
4. **Match strong detections** (score ≥ 0.5) to all confirmed tracks, by overlap.
5. **Match weak detections** to the tracks still left over. A weak box where a
   track is expected is usually a partly hidden object, not noise.
6. **Update tracks.** Unmatched tracks are kept as *lost* for about a second.
   Unmatched strong detections start new tracks, confirmed on a second sighting.
7. **Identify** (`--reid`). A new track shows `ID ?` while up to 3 clear crops
   are collected, then takes a known person's ID or a new one.

## What is used, and why

| Part | Choice | Why |
|---|---|---|
| Detector | YOLO26 small | On sample football frames, small at 960 px found about as many players as medium at 960 px in 40% of the time |
| Tracker | ByteTrack | Fast, needs no training, and uses weak detections to survive partial occlusion |
| Motion model | Kalman filter, constant velocity | Cheap, and accurate enough between consecutive frames |
| Matching | Hungarian algorithm (SciPy) | Finds the best overall assignment, not just the best pair |
| Camera motion | Sparse optical flow + RANSAC (OpenCV) | No neural network, works for any object, 20-30 ms per frame on one CPU core |
| ReID model | OSNet x0.25 (MSMT17) | Separated people as well as the larger OSNet-AIN x1.0 on our test clip, about 4.5x faster |
| Identity store | In-memory gallery | Up to 20 vectors per person, so different views are remembered |

Three design decisions are worth knowing about:

- **ReID runs on top of ByteTrack, not inside it.** ByteTrack handles the easy
  frame-to-frame matching, and appearance is only compared for new tracks. This
  keeps it fast on a CPU, but see the limitations.
- **The gallery prefers a new ID over a wrong one.** A match must be similar
  enough, clearly better than the runner-up, and cannot be someone who was
  visible at the same time as the new track.
- **On-screen graphics are ignored.** A scoreboard never moves, which made the
  estimator think a panning camera was standing still. Such areas are detected
  and masked out.

## Project layout

| Path | Purpose |
|---|---|
| `track_video.py` | Command-line app: reads video, runs the stages, draws the result |
| `bytetrack/tracker.py` | ByteTrack itself; start with `ByteTracker.update()` |
| `bytetrack/kalman_filter.py` | Motion prediction |
| `bytetrack/matching.py` | Overlap (IoU) and assignment |
| `bytetrack/cmc.py` | Camera motion estimation |
| `reid/tracker.py` | Connects ByteTrack to the gallery |
| `reid/gallery.py` | Stores and compares appearance vectors |
| `reid/embedder.py`, `reid/osnet.py` | Turns person crops into vectors |
| `tests/` | Tests; no video or model needed |

## Main options

| Option | Default | Effect |
|---|---|---|
| `--model` | `yolo26s.pt` | Use `yolo26m.pt` for the medium model |
| `--imgsz` | 640 | 960 or more finds more small objects, but is slower |
| `--classes` | all | COCO class ids: 0 person, 2 car, 17 horse, 32 ball |
| `--track-thresh` | 0.5 | Score that separates strong from weak detections |
| `--track-buffer` | 30 | How long lost tracks are kept, in frames at 30 FPS |
| `--reid-thresh` | 0.75 | Higher means fewer wrong matches, but fewer IDs recovered |
| `--reid-memory` | whole video | Seconds to remember people who left |

Run `track_video.py --help` for the rest.

## Results so far

There is no labelled ground truth, so these are comparisons, not accuracy scores.
Fewer IDs usually means fewer broken tracks.

| Test | Without | With |
|---|---|---|
| ReID, crowded street, 414 frames | 56 IDs | 36 IDs |
| CMC, football midfield, 25 FPS | 29 IDs | 27 IDs |
| CMC, same section, every 2nd frame | 43 IDs | 29 IDs |

In the ReID test 10 old IDs were given back. Checked by eye, 7 looked correct,
2 wrong and 1 was unclear. CMC makes little difference when the camera moves
only a few pixels per frame, and one football section showed no clear gain.

## Limitations

- **IDs can switch when people cross**, because ByteTrack matches by position
  only. ReID does not correct this, since it only checks new tracks.
- **ReID is for people only** and relies mostly on clothing, so teammates in the
  same kit are likely to be confused. It has not been tested on football.
- **Camera cuts are not detected.** Use continuous footage.
- **`--reid-thresh` was tuned on a single clip.** Check it on your own video.

## Tests

```bash
uv run --extra video pytest
```

## Credits

- ByteTrack: Zhang et al., [paper](https://arxiv.org/abs/2110.06864)
- OSNet: Zhou et al., adapted from
  [deep-person-reid](https://github.com/KaiyangZhou/deep-person-reid) (MIT, see
  `reid/LICENSE-osnet`)
- YOLO26: [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0;
  check its terms before commercial use)
