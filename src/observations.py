"""Map eye midpoint displacements to symbols and build observation windows."""

from bisect import bisect_left, bisect_right
from collections import Counter
import csv
from dataclasses import dataclass
import math
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory


FPS = 20
OBSERVATIONS = 16
DEFAULT_STATIONARY_PX = 2.0
SYMBOLS = "LRUDS"
TRACK_COLUMNS = ("frame", "time_s", "midpoint_x_px", "midpoint_y_px", "label")
OBSERVATION_COLUMNS = ("frame", "time_s", "dx_px", "dy_px", "symbol", "label")


@dataclass(frozen=True)
class Sample:
    frame: int
    x: float | None
    y: float | None


def direction(dx, dy, stationary_px):
    """Classify a displacement in pixels, with positive y pointing up."""
    horizontal, vertical = abs(dx), abs(dy)
    if max(horizontal, vertical) <= stationary_px:
        return "S"
    if horizontal >= vertical:
        return "R" if dx > 0 else "L"
    return "U" if dy > 0 else "D"


def encode_track(track_path, output_path, stationary_px):
    if not math.isfinite(stationary_px) or stationary_px < 0:
        raise ValueError("The stationary threshold must be a finite number of pixels at or above zero.")

    counts = Counter()
    previous_frame = 0
    previous_point = None
    with track_path.open(encoding="utf-8", newline="") as track:
        rows = csv.DictReader(track)
        if not set(TRACK_COLUMNS).issubset(rows.fieldnames or ()):
            raise ValueError("The input CSV is missing pilot frame, position, time, or label columns.")

        # Publish the output only after a complete pass so a failed rerun leaves the prior file usable.
        with TemporaryDirectory(dir=output_path.parent) as directory:
            staged = Path(directory) / output_path.name
            with staged.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(OBSERVATION_COLUMNS)
                for row in rows:
                    if any(row[column] is None for column in TRACK_COLUMNS):
                        raise ValueError(f"Incomplete input row at line {rows.line_num}.")
                    frame = int(row["frame"])
                    if frame <= previous_frame:
                        raise ValueError(f"Frame IDs must be positive and increasing (found {frame}).")

                    x, y = row["midpoint_x_px"], row["midpoint_y_px"]
                    point = None
                    if x or y:
                        if not x or not y:
                            raise ValueError(f"Frame {frame} contains only one midpoint coordinate.")
                        point = (float(x), float(y))
                        if not all(math.isfinite(value) for value in point):
                            raise ValueError(f"Frame {frame} contains a non-finite midpoint coordinate.")

                    dx, dy, symbol = None, None, ""
                    if point is not None and previous_point is not None and frame == previous_frame + 1:
                        dx = point[0] - previous_point[0]
                        dy = point[1] - previous_point[1]
                        symbol = direction(dx, dy, stationary_px)
                    writer.writerow([frame, row["time_s"], dx, dy, symbol, row["label"]])
                    counts[symbol] += 1
                    previous_frame, previous_point = frame, point

            if not counts:
                raise ValueError("The input track contains no frames.")
            staged.replace(output_path)
    return counts


def smooth_midpoints(samples):
    smoothed = samples.copy()
    for index in range(1, len(samples) - 1):
        neighbors = samples[index - 1:index + 2]
        if all(sample.x is not None and sample.y is not None for sample in neighbors):
            x = median(sample.x for sample in neighbors)
            y = median(sample.y for sample in neighbors)
            smoothed[index] = Sample(samples[index].frame, x, y)
    return smoothed


def at_twenty_fps(track):
    # Map each 20 Hz tick to the nearest 30 Hz frame, rounding half a frame forward.
    return [sample for index, sample in enumerate(track) if index % 3 != 1]


def window_symbols(samples):
    if len(samples) != OBSERVATIONS + 1:
        return "", "short_event"
    if any(point.x is None or point.y is None for point in samples):
        return "", "tracking_gap"
    symbols = []
    for previous, current in zip(samples, samples[1:]):
        symbols.append(direction(current.x - previous.x, current.y - previous.y, DEFAULT_STATIONARY_PX))
    return "".join(symbols), ""


def labelled_windows(samples, events, labels):
    frame_numbers = [sample.frame for sample in samples]
    for event in events:
        if event.gesture not in ("Nod", "Shake"):
            continue
        left = bisect_left(frame_numbers, event.first)
        right = bisect_right(frame_numbers, event.last)
        size = OBSERVATIONS + 1
        if right - left < size:
            yield event.gesture, event.first, event.last, "", "short_event"
            continue
        start = left + (right - left - size) // 2
        window = samples[start:start + size]
        symbols, issue = window_symbols(window)
        yield event.gesture, window[0].frame, window[-1].frame, symbols, issue

    # Take 16-step windows from annotated background. Adjacent windows share only a position.
    for start in range(0, len(samples) - OBSERVATIONS, OBSERVATIONS):
        window = samples[start:start + OBSERVATIONS + 1]
        first, last = window[0].frame, window[-1].frame
        if all(labels.get(frame) == "background" for frame in range(first, last + 1)):
            symbols, issue = window_symbols(window)
            yield "Background", first, last, symbols, issue
