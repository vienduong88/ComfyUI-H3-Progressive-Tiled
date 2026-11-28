"""Overlapping H3 AV windows, measured in decoded video frames (24 fps)."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class TemporalWindow:
    start: int
    end: int
    audio_start: int
    audio_end: int


def frame_edges(tokens):
    edges = [0]
    for i in range(tokens):
        edges.append(edges[-1] + (1, 4, 4, 4, 4)[i % 5])
    return edges


def plan_windows(video_t, audio_t, enabled=False, seconds=5.0, context_frames=24):
    if not enabled:
        return [TemporalWindow(0, video_t, 0, audio_t)]
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Segment seconds must be finite and greater than zero.")
    if not isinstance(context_frames, int) or context_frames < 0:
        raise ValueError("Context frames must be a non-negative integer.")
    edges = frame_edges(video_t)
    audio_edges = [round(frame * audio_t / edges[-1]) for frame in edges]
    windows = []
    start = 0
    while start < video_t:
        end = min(video_t, bisect_left(edges, edges[start] + seconds * 24))
        end = max(start + 1, end)
        if audio_edges[end] <= audio_edges[start]:
            raise ValueError("Segment is too short to contain an H3 audio token; increase segment seconds.")
        windows.append(TemporalWindow(start, end, audio_edges[start], audio_edges[end]))
        if end == video_t:
            break
        # Snap outward to whole video tokens; cap context to retain forward progress.
        start = max(start + 1, min(end, bisect_right(edges, edges[end] - context_frames) - 1))
    return windows


def slice_av(family, samples, window):
    video, audio = family.split(samples)
    return family.join(video[:, :, window.start:window.end].clone(),
                       audio[..., window.audio_start:window.audio_end].clone())


def feather(length, left, right):
    weight = torch.ones(length, dtype=torch.float32)
    def ramp(n):
        return torch.sin((torch.arange(n) + 0.5) * (math.pi / (2 * n))).square()
    if left:
        weight[:left] *= ramp(left)
    if right:
        weight[-right:] *= ramp(right).flip(0)
    return weight


class TemporalAssembly:
    def __init__(self, family, template, windows):
        self.family, self.windows = family, windows
        video, audio = family.split(template)
        self.dtypes = video.dtype, audio.dtype
        self.video = torch.zeros_like(video, device="cpu", dtype=torch.float32)
        self.audio = torch.zeros_like(audio, device="cpu", dtype=torch.float32)
        self.video_weight = torch.zeros(video.shape[2])
        self.audio_weight = torch.zeros(audio.shape[-1])

    def add(self, index, samples):
        window = self.windows[index]
        previous = self.windows[index-1] if index else None
        following = self.windows[index+1] if index+1 < len(self.windows) else None
        video, audio = self.family.split(samples)
        for value, total, coverage, start, end, left, right in (
            (video, self.video, self.video_weight, window.start, window.end,
             max(0, previous.end-window.start) if previous else 0,
             max(0, window.end-following.start) if following else 0),
            (audio, self.audio, self.audio_weight, window.audio_start, window.audio_end,
             max(0, previous.audio_end-window.audio_start) if previous else 0,
             max(0, window.audio_end-following.audio_start) if following else 0),
        ):
            weights = feather(end-start, left, right)
            if value.ndim == 5:
                total[:, :, start:end] += value.float() * weights[None, None, :, None, None]
            else:
                total[..., start:end] += value.float() * weights
            coverage[start:end] += weights

    def finish(self):
        return self.family.join(
            (self.video / self.video_weight[None, None, :, None, None]).to(self.dtypes[0]),
            (self.audio / self.audio_weight).to(self.dtypes[1]))


def set_window_coordinates(coordinates, window):
    edges = frame_edges(window.end)
    coordinates.video_times = [frame * (5.0 / 3.0) for frame in edges[window.start:window.end]]
    coordinates.audio_start = window.audio_start


def clear_window_coordinates(coordinates):
    coordinates.video_times = None
    coordinates.audio_start = 0
