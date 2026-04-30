import os
import glob
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from typing import List, Tuple

from transcribe.settings import SEGMENT_SECONDS


class AudioProcessingError(RuntimeError):
    pass


@dataclass
class AudioSplitResult:
    segments_dir: str
    segments: List[Tuple[int, str, int, int]]


def _run_subprocess(cmd: List[str], timeout: int = 1800) -> subprocess.CompletedProcess:
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as e:
        raise AudioProcessingError(
            f"Command timed out after {timeout}s: {' '.join(cmd)}"
        ) from e
    except FileNotFoundError as e:
        raise AudioProcessingError(f"Required executable not found: {cmd[0]}") from e

    if result.returncode != 0:
        raise AudioProcessingError(
            "Subprocess failed.\n"
            f"Command: {' '.join(cmd)}\n\n"
            f"Return code: {result.returncode}\n\n"
            f"STDOUT:\n{result.stdout}\n\n"
            f"STDERR:\n{result.stderr}"
        )

    return result


def get_audio_duration_seconds(file_path: str) -> int:
    result = _run_subprocess(
        [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            file_path,
        ],
        timeout=30,
    )

    try:
        duration = float(result.stdout.strip())
    except ValueError as e:
        raise AudioProcessingError(
            f"Could not parse duration from ffprobe output for file: {file_path}\n"
            f"Raw output: {result.stdout!r}"
        ) from e

    return max(1, int(duration))


def _validate_file_exists_and_nonempty(path: str, label: str) -> None:
    if not os.path.exists(path):
        raise AudioProcessingError(f"{label} was not created: {path}")
    if os.path.getsize(path) <= 0:
        raise AudioProcessingError(f"{label} is empty: {path}")


def split_audio_file(
    input_path: str,
    segment_seconds: int = SEGMENT_SECONDS,
) -> AudioSplitResult:
    """
    Fast version:
    - mp3 input: single ffmpeg call, segment muxer, stream copy
    - wav/m4a/other input: single ffmpeg call, segment muxer, encode directly to mp3
    """
    if not os.path.exists(input_path):
        raise AudioProcessingError(f"Input audio file does not exist: {input_path}")

    _validate_file_exists_and_nonempty(input_path, "Input audio file")

    if segment_seconds <= 0:
        raise ValueError("segment_seconds must be > 0")

    duration = get_audio_duration_seconds(input_path)
    segments_dir = tempfile.mkdtemp(prefix="segments_")
    output_pattern = os.path.join(segments_dir, "segment_%03d.mp3")

    ext = os.path.splitext(input_path)[1].lower()

    if ext == ".mp3":
        # Fastest path: split mp3 directly without re-encoding
        cmd = [
            "ffmpeg",
            "-y",
            "-i", input_path,
            "-f", "segment",
            "-segment_time", str(segment_seconds),
            "-reset_timestamps", "1",
            "-c", "copy",
            output_pattern,
        ]
    else:
        # wav / m4a / others: split and encode to mp3 in one pass
        cmd = [
            "ffmpeg",
            "-y",
            "-i", input_path,
            "-vn",
            "-f", "segment",
            "-segment_time", str(segment_seconds),
            "-reset_timestamps", "1",
            "-ac", "1",
            "-ar", "16000",
            "-c:a", "libmp3lame",
            "-b:a", "64k",
            output_pattern,
        ]

    _run_subprocess(cmd, timeout=1800)

    segment_paths = sorted(glob.glob(os.path.join(segments_dir, "segment_*.mp3")))
    if not segment_paths:
        raise AudioProcessingError("No audio segments were created.")

    segments: List[Tuple[int, str, int, int]] = []

    for i, seg_path in enumerate(segment_paths, start=1):
        _validate_file_exists_and_nonempty(seg_path, f"Segment {i}")

        start = (i - 1) * segment_seconds
        end = min(start + segment_seconds, duration)

        # optional: for last segment, use actual probed duration if you want more precision
        if i == len(segment_paths):
            try:
                actual_seg_duration = get_audio_duration_seconds(seg_path)
                end = min(start + actual_seg_duration, duration)
            except Exception:
                pass

        segments.append((i, seg_path, start, end))

    return AudioSplitResult(
        segments_dir=segments_dir,
        segments=segments,
    )


def cleanup_audio_split_result(result: AudioSplitResult) -> None:
    if result and result.segments_dir and os.path.exists(result.segments_dir):
        shutil.rmtree(result.segments_dir, ignore_errors=True)