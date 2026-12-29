"""Track objects in a video with YOLO detections + ByteTrack.

    uv run --extra video track_video.py --classes 0            # crowd.mp4
    uv run --extra video track_video.py other.mp4 --classes 0
    uv run --extra video track_video.py --classes 0 --reid     # returning people keep their ID
    uv run --extra video track_video.py match.mp4 --classes 0 --cmc   # moving camera
"""

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

from bytetrack import ByteTracker

DEFAULT_SOURCE = str(Path(__file__).parent / "people_with_mask.mp4")

# BGR colors, ordered so that consecutive ids look different.
PALETTE = [(60, 60, 255), (80, 200, 60), (255, 130, 30), (0, 200, 255),
           (230, 60, 200), (220, 220, 40), (30, 120, 255), (180, 120, 255)]
PENDING = (150, 150, 150)


def draw(frame, tracks, names, show_class=True):
    """Draw boxes, then large ID labels on top so no box line crosses them.

    tracks: [(id, track)]; an id of None means ReID has not decided yet.
    """
    height, width = frame.shape[:2]
    scale = max(0.6, height / 720)  # keep labels readable at any resolution
    thick = max(2, round(2 * scale))
    pad = round(6 * scale)
    font = cv2.FONT_HERSHEY_SIMPLEX

    boxes = [t.box.round().astype(int).tolist() for _, t in tracks]
    colors = [PENDING if i is None else PALETTE[i % len(PALETTE)] for i, _ in tracks]
    for (x1, y1, x2, y2), color in zip(boxes, colors):
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)

    for (i, track), (x1, y1, _, _), color in zip(tracks, boxes, colors):
        label = "ID ?" if i is None else f"ID {i}"
        if show_class:
            label = f"{names[track.class_id]} {label}"
        (tw, th), _ = cv2.getTextSize(label, font, scale, thick)
        w, h = tw + 2 * pad, th + 2 * pad
        x = max(0, min(x1, width - w))  # keep the label inside the frame
        y = max(0, min(y1 - h, height - h))
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, -1)
        blue, green, red = color
        dark = 0.114 * blue + 0.587 * green + 0.299 * red > 140
        cv2.putText(frame, label, (x + pad, y + pad + th), font, scale,
                    (0, 0, 0) if dark else (255, 255, 255), thick, cv2.LINE_AA)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", nargs="?", default=DEFAULT_SOURCE,
                   help="video path, or a webcam index such as 0 (default: crowd.mp4)")
    p.add_argument("-o", "--output",
                   help="default: outputs/tracked.mp4, or outputs/tracked_reid.mp4 with --reid")
    p.add_argument("--model", default="yolo26s.pt", help="e.g. yolo26s.pt or yolo26m.pt")
    p.add_argument("--imgsz", type=int, default=640,
                   help="detector input size; 960 or more helps with small objects")
    p.add_argument("--start", type=float, default=0, help="skip this many seconds")
    p.add_argument("--duration", type=float, help="process only this many seconds")
    p.add_argument("--classes", type=int, nargs="*", help="COCO class ids, e.g. 0 = person")
    p.add_argument("--track-thresh", type=float, default=0.5)
    p.add_argument("--match-thresh", type=float, default=0.8)
    p.add_argument("--track-buffer", type=int, default=30)
    p.add_argument("--cmc", action="store_true",
                   help="compensate for camera motion (pan, zoom, shake)")
    p.add_argument("--reid", action="store_true",
                   help="recognise returning people by appearance (persons only)")
    p.add_argument("--reid-thresh", type=float, default=0.75,
                   help="similarity needed to reuse an ID; higher = stricter")
    p.add_argument("--reid-memory", type=float,
                   help="seconds to remember people who left (default: whole video)")
    p.add_argument("--show", action="store_true", help="live preview, q to quit")
    args = p.parse_args()
    if args.output is None:
        args.output = "outputs/tracked_reid.mp4" if args.reid else "outputs/tracked.mp4"

    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {args.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    for _ in range(round(args.start * fps)):
        cap.grab()
    max_frames = float("inf") if args.duration is None else round(args.duration * fps)

    model = YOLO(args.model)
    tracker = ByteTracker(track_thresh=args.track_thresh, match_thresh=args.match_thresh,
                          track_buffer=args.track_buffer, frame_rate=fps)
    camera = None
    if args.cmc:
        from bytetrack.cmc import CameraMotion

        camera = CameraMotion()
    reid = None
    if args.reid:
        from reid import ReIDTracker
        from reid.embedder import Embedder

        max_age = None if args.reid_memory is None else round(args.reid_memory * fps)
        reid = ReIDTracker(tracker, Embedder(), threshold=args.reid_thresh, max_age=max_age)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    show_class = args.classes is None or len(args.classes) != 1
    writer, frames, ids = None, 0, set()
    try:
        while frames < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            # conf must stay low: ByteTrack's second pass needs the weak boxes.
            det = model.predict(frame, conf=tracker.low_thresh, classes=args.classes,
                                imgsz=args.imgsz, verbose=False)[0].boxes.cpu().numpy()
            warp = camera.estimate(frame, det.xyxy) if camera else None
            if reid:
                tracks = reid.update(frame, det.xyxy, det.conf, det.cls, warp)
            else:
                tracks = [(t.track_id, t) for t in
                          tracker.update(det.xyxy, det.conf, det.cls, warp)]
            ids.update(i for i, _ in tracks if i is not None)
            draw(frame, tracks, model.names, show_class=show_class)
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                if not writer.isOpened():
                    raise SystemExit(f"Cannot write {args.output}")
            writer.write(frame)
            frames += 1
            if args.show:
                cv2.imshow("ByteTrack", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()
    if not frames:
        raise SystemExit("No frames could be read")
    print(f"{frames} frames, {len(ids)} track ids -> {args.output}")
    if camera:
        print(f"camera motion could not be estimated in {camera.failures} frames")
    if reid:
        print(f"{len(reid.matches)} times a new track was given a known person's ID back")


if __name__ == "__main__":
    main()
