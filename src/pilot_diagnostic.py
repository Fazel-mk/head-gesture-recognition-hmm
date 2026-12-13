"""Render the reviewed pilot nod and inspect its first rightward HMM observation."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory

from .ccdb_experiments import REVIEW_STARTS, VIDEO_PATH
from .dataset import RECORDING, RESULTS, load_labels, load_track
from .observations import at_twenty_fps, labelled_windows
from .feature_extraction import eye_centers


INK = (35, 31, 25)  # OpenCV uses BGR.
WHITE = (244, 245, 248)
MIDPOINT = (224, 224, 65)
FOCUS = (75, 180, 255)


def caption(cv2, canvas, value, x, y, size=0.60, color=WHITE):
    cv2.putText(canvas, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def mark_midpoint(cv2, image, x, y):
    center = (round(x), round(y))
    cv2.drawMarker(image, center, INK, cv2.MARKER_CROSS, 15, 3, cv2.LINE_AA)
    cv2.drawMarker(image, center, MIDPOINT, cv2.MARKER_CROSS, 15, 1, cv2.LINE_AA)


def render_clip(path, video, fps, event, track, window, symbols, focus):
    import cv2

    capture = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
    pair = []
    writer = None
    try:
        if not capture.set(cv2.CAP_PROP_POS_FRAMES, event.first - 1):
            raise ValueError(f"Could not seek to frame {event.first} in {video}")
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(str(path), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"avc1"),
                                 fps, (width, height + 124))
        if not writer.isOpened():
            raise ValueError("OpenCV could not open the H.264 video writer.")

        steps = {point.frame: i for i, point in enumerate(window[1:])}
        step = None
        for number in range(event.first, event.last + 1):
            ok, image = capture.read()
            seconds = (number - 1) / fps
            if not ok or not math.isclose(capture.get(cv2.CAP_PROP_POS_MSEC), seconds * 1000, abs_tol=1):
                raise ValueError(f"Could not align the decoded video at frame {number}.")
            if number in focus:
                pair.append(image.copy())
            point = track[number - 1]
            canvas = cv2.copyMakeBorder(image, 0, 124, 0, 0, cv2.BORDER_CONSTANT, value=INK)
            if point.x is not None and point.y is not None:
                mark_midpoint(cv2, canvas, point.x, height - point.y)
            caption(cv2, canvas, f"{RECORDING}  /  Nod     {seconds:.3f} s  /  frame {number}", 16, height + 26)
            if number in steps:
                step = steps[number]
            if number > window[-1].frame or number < window[0].frame:
                status = "Outside the central HMM window"
                step = None
            elif step is None:
                status = "First HMM position"
            else:
                status = f"Latest HMM step {step + 1} of {len(symbols)}    {symbols[step]}"
            caption(cv2, canvas, status, 16, height + 56)
            for i, symbol in enumerate(symbols):
                x = 17 + 38 * i
                color = FOCUS if symbol == "R" else WHITE
                if i == step:
                    cv2.rectangle(canvas, (x - 5, height + 71), (x + 23, height + 102), color, 2)
                caption(cv2, canvas, symbol, x + 1, height + 94, 0.65, color)
            writer.write(canvas)
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    return pair


def eye_region_motion(cv2, images, eyes):
    """Median image motion near both eyes, measured independently of the second detection."""
    import numpy as np

    before, after = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in images]
    left, right = eyes
    span = right[0] - left[0]
    mask = np.zeros_like(before)
    top_left = (round(left[0] - span / 3), round(min(left[1], right[1]) - span / 2))
    bottom_right = (round(right[0] + span / 3), round(max(left[1], right[1]) + span / 2))
    cv2.rectangle(mask, top_left, bottom_right, 255, -1)
    corners = cv2.goodFeaturesToTrack(before, maxCorners=60, qualityLevel=0.015, minDistance=4, mask=mask)
    if corners is None:
        return None
    forward, ok, _ = cv2.calcOpticalFlowPyrLK(before, after, corners, None)
    back, back_ok, _ = cv2.calcOpticalFlowPyrLK(after, before, forward, None)
    error = np.linalg.norm((corners - back).reshape(-1, 2), axis=1)
    kept = (ok.ravel() != 0) & (back_ok.ravel() != 0) & (error <= 0.5)
    if not kept.any():
        return None
    dx, dy = np.median((forward - corners).reshape(-1, 2)[kept], axis=0)
    return dx, -dy, int(kept.sum())


def render_pair(path, images, points, fps):
    import cv2
    import numpy as np

    face = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml")
    eye = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml")
    height, width = images[0].shape[:2]
    a, b = points
    # Use identical crop coordinates so small translations remain visible.
    x0 = max(0, min(width - 166, round(a.x) - 83))
    y0 = max(0, min(height - 94, round(height - a.y) - 47))
    board = np.full((532, 1056, 3), INK, np.uint8)
    caption(cv2, board, f"{RECORDING}  /  Nod  /  Rightward HMM step", 20, 35, 0.86)
    caption(cv2, board, "Rings: detected eye centers     Cross: tracked midpoint     Same crop at 3x", 20, 65)
    pairs = []
    for i, (image, point) in enumerate(zip(images, points, strict=True)):
        centers = eye_centers(cv2, image, face, eye)
        if centers is None or not np.allclose(np.mean(centers, axis=0), (point.x, height - point.y),
                                               rtol=0, atol=0.01):
            raise ValueError(f"Eye detections differ from the saved track at frame {point.frame}.")
        pairs.append(centers)
        zoom = cv2.resize(image[y0:y0 + 94, x0:x0 + 166], (498, 282), interpolation=cv2.INTER_NEAREST)
        # The center of an original pixel lies in the middle of its 3-by-3 block.
        for x, y in centers:
            center = (round((x - x0) * 3 + 1), round((y - y0) * 3 + 1))
            cv2.circle(zoom, center, 8, INK, 3, cv2.LINE_AA)
            cv2.circle(zoom, center, 8, FOCUS, 1, cv2.LINE_AA)
        mark_midpoint(cv2, zoom, (point.x - x0) * 3 + 1, (height - point.y - y0) * 3 + 1)
        x = 20 + 518 * i
        caption(cv2, board, f"Frame {point.frame}    {(point.frame - 1) / fps:.3f} s", x, 102, 0.70)
        board[115:397, x:x + 498] = zoom

    detected = f"Eye midpoint:  {b.x - a.x:+.2f} px right,  {b.y - a.y:+.2f} px up"
    caption(cv2, board, detected, 20, 437, 0.78, MIDPOINT)
    flow = eye_region_motion(cv2, images, pairs[0])
    measured = "Image motion: no reliable corners"
    if flow is not None:
        dx, dy, count = flow
        measured = f"Image motion:  {dx:+.2f} px right,  {dy:+.2f} px up  (median of {count} corners)"
    caption(cv2, board, measured, 20, 479, 0.73)
    caption(cv2, board, "Distances are measured in the original video pixels.", 20, 514, 0.55)
    if not cv2.imwrite(str(path), board):
        raise OSError(f"Could not write {path}")
    return detected, measured


def run_nod_diagnostic(root):
    fps, count, events, labels = load_labels(root)
    event = next((e for e in events if e.gesture == "Nod" and e.first == REVIEW_STARTS["Nod"]), None)
    if event is None:
        raise ValueError("The reviewed pilot nod is missing from the event file.")
    RESULTS.mkdir(exist_ok=True)
    track = load_track(root, RECORDING, fps, count, labels)
    samples = at_twenty_fps(track)
    _, first, last, symbols, issue = next(labelled_windows(samples, [event], labels))
    if issue or "R" not in symbols:
        raise ValueError(f"No rightward step to inspect in the reviewed window ({issue or symbols}).")
    window = [p for p in samples if first <= p.frame <= last]
    index = symbols.index("R")
    points = window[index:index + 2]
    focus = [p.frame for p in points]
    with TemporaryDirectory(dir=RESULTS) as directory:
        clip = Path(directory) / "pilot_nod_diagnostic.mp4"
        still = clip.with_suffix(".png")
        images = render_clip(clip, root / VIDEO_PATH, fps, event, track, window, symbols, focus)
        detected, measured = render_pair(still, images, points, fps)
        for output in (clip, still):
            output.replace(RESULTS / output.name)
    print(f"Window {first}-{last}: {symbols}; R on frames {focus[0]} -> {focus[1]}")
    print(detected)
    print(measured)
    print(f"Saved the annotated clip and frame comparison in {RESULTS}")
