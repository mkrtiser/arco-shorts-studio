from __future__ import annotations

import json
import math
import subprocess
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .config import AnalysisConfig
from .media import ffmpeg_executable


Progress = Callable[[str], None]
PULSE_INTERVAL_SECONDS = 0.05


@dataclass
class Candidate:
    rank: int
    start: float
    end: float
    score: float
    reasons: list[str]
    components: dict[str, float]

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class Timeline:
    interval: float
    duration: float
    energy: list[float]
    flux: list[float]
    motion: list[float]
    sharpness: list[float]
    face_presence: list[float]
    focus_x: list[float]
    focus_y: list[float]
    intonation: list[float] = field(default_factory=list)
    shot_changes: list[float] = field(default_factory=list)
    subject_visibility: float = 0.0
    identity_clusters: int = 0
    identity_reference_score: float = 0.0
    reference_profile_used: bool = False
    focus_interval: float = 0.0
    focus_presence: list[float] = field(default_factory=list)
    partial_face_ratio: float = 0.0
    portrait_safe_ratio: float = 0.0
    portrait_fit_ratio: float = 0.0
    subject_detected: list[float] = field(default_factory=list)
    face_edge_risk: list[float] = field(default_factory=list)
    portrait_safe: list[float] = field(default_factory=list)
    portrait_fit: list[float] = field(default_factory=list)
    performance_fit_ratio: float = 0.0
    performance_fit: list[float] = field(default_factory=list)
    face_width: list[float] = field(default_factory=list)
    chroma: list[list[float]] = field(default_factory=list)
    action_x: list[float] = field(default_factory=list)
    action_y: list[float] = field(default_factory=list)
    action_presence: list[float] = field(default_factory=list)
    pulse_interval: float = PULSE_INTERVAL_SECONDS
    pulse: list[float] = field(default_factory=list)
    audio_rms: list[float] = field(default_factory=list)
    soloist_evidence: list[float] = field(default_factory=list)
    subject_selection: str = ""

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), ensure_ascii=False), encoding="utf-8")


def robust_normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return values
    finite = values[np.isfinite(values)]
    if not finite.size:
        return np.zeros_like(values)
    low, high = np.percentile(finite, [10, 90])
    if high - low < 1e-9:
        return np.zeros_like(values)
    return np.clip((np.nan_to_num(values, nan=low) - low) / (high - low), 0.0, 1.0)


def _smooth(values: np.ndarray, width: int = 5) -> np.ndarray:
    if values.size < 2 or width <= 1:
        return values
    width = min(width, values.size)
    kernel = np.ones(width, dtype=np.float64) / width
    return np.convolve(values, kernel, mode="same")


def _extract_pulse_envelope(
    samples: np.ndarray,
    rate: int,
    interval: float = PULSE_INTERVAL_SECONDS,
) -> np.ndarray:
    """Return a fine-grained attack envelope for beat-phase matching.

    The ordinary analysis grid is intentionally coarse and cheap. A loop cut,
    however, needs roughly 50 ms timing precision: two harmonically compatible
    notes can still feel wrong when the second one lands between beats.
    """
    samples = np.asarray(samples, dtype=np.float32)
    if samples.size < 128 or rate <= 0:
        return np.zeros(1, dtype=np.float64)
    hop = max(128, int(round(rate * max(0.02, float(interval)))))
    bins = max(1, int(math.ceil(samples.size / hop)))
    spectral_flux = np.zeros(bins, dtype=np.float64)
    energy_rise = np.zeros(bins, dtype=np.float64)
    window = np.hanning(hop).astype(np.float32)
    frequencies = np.fft.rfftfreq(hop, d=1.0 / rate)
    useful = (frequencies >= 70.0) & (frequencies <= 6500.0)
    previous_spectrum: np.ndarray | None = None
    previous_rms = 0.0
    for index in range(bins):
        chunk = samples[index * hop : (index + 1) * hop]
        if not chunk.size:
            continue
        if chunk.size < hop:
            chunk = np.pad(chunk, (0, hop - chunk.size))
        rms = math.sqrt(float(np.mean(chunk * chunk)) + 1e-12)
        energy_rise[index] = max(0.0, rms - previous_rms)
        previous_rms = rms
        spectrum = np.log1p(30.0 * np.abs(np.fft.rfft(chunk * window)))
        spectrum = spectrum[useful]
        if previous_spectrum is not None:
            spectral_flux[index] = float(np.mean(np.maximum(spectrum - previous_spectrum, 0.0)))
        previous_spectrum = spectrum
    pulse = 0.84 * robust_normalize(spectral_flux) + 0.16 * robust_normalize(energy_rise)
    if pulse.size >= 3:
        pulse = np.convolve(pulse, np.asarray([0.16, 0.68, 0.16]), mode="same")
    return np.clip(pulse, 0.0, 1.0)


def _pulse_period(values: np.ndarray, interval: float) -> tuple[float, float]:
    """Estimate a beat/subdivision period and its periodicity confidence."""
    values = np.asarray(values, dtype=np.float64)
    if values.size < 8:
        return 0.0, 0.0
    threshold = float(np.percentile(values, 58))
    accents = np.maximum(values - threshold, 0.0)
    if float(np.linalg.norm(accents)) < 1e-7:
        return 0.0, 0.0
    minimum_lag = max(2, int(round(0.25 / interval)))
    maximum_lag = min(values.size // 2, int(round(1.50 / interval)))
    best_lag = 0
    best_score = -1.0
    for lag in range(minimum_lag, maximum_lag + 1):
        left = accents[:-lag]
        right = accents[lag:]
        denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
        if denominator <= 1e-9:
            continue
        score = float(np.dot(left, right) / denominator)
        # Prefer the shorter metrical subdivision when two lags are harmonics
        # with almost identical evidence; it makes a missed pulse more visible.
        score -= 0.012 * (lag - minimum_lag) / max(1, maximum_lag - minimum_lag)
        if score > best_score:
            best_lag = lag
            best_score = score
    if best_lag <= 0:
        return 0.0, 0.0
    return best_lag * interval, float(np.clip(best_score, 0.0, 1.0))


def pulse_continuity_metrics(
    values: list[float] | np.ndarray,
    interval: float,
    start: float,
    end: float,
) -> dict[str, float]:
    """Measure whether an end-to-start jump preserves the musical pulse."""
    array = np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0)
    interval = max(0.01, float(interval))
    start = max(0.0, float(start))
    end = max(start + interval, float(end))
    if array.size < 8:
        return {
            "score": 0.45, "evidence": 0.0, "periodicity": 0.0,
            "tempo_match": 0.5, "duration_alignment": 0.5,
            "boundary_alignment": 0.5, "period_seconds": 0.0,
            "tempo_bpm": 0.0, "boundary_gap_seconds": 0.0,
            "duration_beats": 0.0,
        }
    left = max(0, min(array.size - 1, int(math.floor(start / interval))))
    right = max(left + 1, min(array.size, int(math.ceil(end / interval))))
    times = np.arange(left, right, dtype=np.float64) * interval
    keep = (times >= start - interval * 0.25) & (times < end)
    segment = np.clip(array[left:right][keep], 0.0, 1.0)
    times = times[keep]
    if segment.size < 8:
        return pulse_continuity_metrics([], interval, start, end)

    period, periodicity = _pulse_period(segment, interval)
    spread = float(np.percentile(segment, 90) - np.percentile(segment, 50))
    evidence = float(np.clip(spread / 0.38, 0.0, 1.0))
    if period <= 0.0:
        return {
            "score": 0.35, "evidence": evidence, "periodicity": 0.0,
            "tempo_match": 0.35, "duration_alignment": 0.35,
            "boundary_alignment": 0.35, "period_seconds": 0.0,
            "tempo_bpm": 0.0, "boundary_gap_seconds": 0.0,
            "duration_beats": 0.0,
        }

    duration = end - start
    duration_beats = duration / period
    integer_error = abs(duration_beats - round(duration_beats))
    duration_alignment = math.exp(-((integer_error / 0.16) ** 2))

    local_seconds = min(8.0, max(3.0, duration * 0.42))
    local_bins = max(8, int(round(local_seconds / interval)))
    start_period, start_periodicity = _pulse_period(segment[:local_bins], interval)
    end_period, end_periodicity = _pulse_period(segment[-local_bins:], interval)
    if start_period > 0.0 and end_period > 0.0:
        ratios = [
            start_period / end_period,
            2.0 * start_period / end_period,
            start_period / (2.0 * end_period),
        ]
        tempo_error = min(abs(math.log(max(1e-9, ratio))) for ratio in ratios)
        tempo_match = math.exp(-((tempo_error / 0.13) ** 2))
        tempo_match *= 0.65 + 0.35 * min(start_periodicity, end_periodicity)
    else:
        tempo_match = 0.42

    peak_threshold = max(0.18, float(np.percentile(segment, 68)))
    peak_mask = segment >= peak_threshold
    if segment.size >= 3:
        peak_mask[1:-1] &= (
            (segment[1:-1] >= segment[:-2])
            & (segment[1:-1] >= segment[2:])
        )
    peak_indices = np.flatnonzero(peak_mask)
    boundary_gap = 0.0
    boundary_alignment = 0.25
    if peak_indices.size >= 2:
        search_span = max(2, int(math.ceil(2.2 * period / interval)))
        early = peak_indices[peak_indices <= search_span]
        late = peak_indices[peak_indices >= segment.size - 1 - search_span]
        if early.size and late.size:
            first_time = float(times[int(early[0])])
            last_time = float(times[int(late[-1])])
            boundary_gap = max(0.0, end - last_time) + max(0.0, first_time - start)
            gap_ratio = boundary_gap / period
            boundary_alignment = math.exp(-(((gap_ratio - 1.0) / 0.22) ** 2))

    score = (
        0.38 * boundary_alignment
        + 0.25 * duration_alignment
        + 0.22 * tempo_match
        + 0.15 * periodicity
    )
    # When attacks are too weak to prove a beat, remain cautious rather than
    # awarding a seamless loop from loudness or pitch alone.
    score = (0.42 + 0.58 * evidence) * score + (1.0 - evidence) * 0.20
    return {
        "score": float(np.clip(score, 0.0, 1.0)),
        "evidence": evidence,
        "periodicity": periodicity,
        "tempo_match": float(np.clip(tempo_match, 0.0, 1.0)),
        "duration_alignment": float(np.clip(duration_alignment, 0.0, 1.0)),
        "boundary_alignment": float(np.clip(boundary_alignment, 0.0, 1.0)),
        "period_seconds": period,
        "tempo_bpm": 60.0 / period,
        "boundary_gap_seconds": boundary_gap,
        "duration_beats": duration_beats,
    }


def _read_analysis_wave(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as handle:
        rate = handle.getframerate()
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        raw = handle.readframes(handle.getnframes())
    if width != 2:
        raise RuntimeError("FFmpeg вернул неожиданный формат PCM")
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples, rate


def _audio_rms_envelope(samples: np.ndarray, rate: int, interval: float) -> np.ndarray:
    """Unnormalised levels on the pulse grid; preserve the depth of a decay."""
    hop = max(128, round(rate * interval))
    whole_bins, remainder = divmod(len(samples), hop)
    blocks = samples[:whole_bins * hop].reshape(whole_bins, hop)
    levels = np.sqrt(np.mean(np.square(blocks), axis=1))
    if remainder:
        levels = np.append(levels, np.sqrt(np.mean(np.square(samples[-remainder:]))))
    return levels


def cached_audio_rms(path: Path, interval: float = PULSE_INTERVAL_SECONDS) -> list[float]:
    """Upgrade a previous analysis without redoing audio FFTs or pose tracking."""
    try:
        samples, rate = _read_analysis_wave(path)
    except (OSError, EOFError, wave.Error, RuntimeError):
        return []
    return _audio_rms_envelope(samples, rate, interval).tolist()


def _extract_audio_features(
    video: Path, cache: Path, interval: float, progress: Progress
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    audio_path = cache / "analysis_audio.wav"
    command = [
        ffmpeg_executable(), "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(video), "-vn", "-ac", "1", "-ar", "16000",
        "-c:a", "pcm_s16le", str(audio_path),
    ]
    try:
        subprocess.run(
            command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.CalledProcessError:
        progress("Аудиодорожка не найдена; оценка продолжится по изображению")
        return (
            np.zeros(1), np.zeros(1), np.full(1, 0.5),
            np.zeros((1, 12), dtype=np.float64), np.zeros(1), np.empty(0), 0.0,
        )

    samples, rate = _read_analysis_wave(audio_path)
    bin_size = max(1, int(rate * interval))
    bins = int(math.ceil(samples.size / bin_size))
    energy = np.zeros(bins, dtype=np.float64)
    flux = np.zeros(bins, dtype=np.float64)
    chroma = np.zeros((bins, 12), dtype=np.float64)
    previous_spectrum: np.ndarray | None = None
    for index in range(bins):
        chunk = samples[index * bin_size : (index + 1) * bin_size]
        if not chunk.size:
            continue
        energy[index] = math.sqrt(float(np.mean(chunk * chunk)) + 1e-12)
        if chunk.size >= 64:
            windowed = chunk * np.hanning(chunk.size)
            spectrum = np.abs(np.fft.rfft(windowed))
            spectrum /= float(spectrum.sum()) + 1e-12
            frequencies = np.fft.rfftfreq(chunk.size, d=1.0 / rate)
            tonal = (frequencies >= 80.0) & (frequencies <= 3000.0)
            if np.any(tonal):
                midi = np.rint(69.0 + 12.0 * np.log2(frequencies[tonal] / 440.0))
                pitch_classes = np.mod(midi.astype(np.int64), 12)
                np.add.at(chroma[index], pitch_classes, spectrum[tonal])
                chroma[index] /= float(chroma[index].sum()) + 1e-12
            if previous_spectrum is not None and previous_spectrum.shape == spectrum.shape:
                flux[index] = float(np.maximum(spectrum - previous_spectrum, 0).sum())
            previous_spectrum = spectrum
    intonation = _estimate_intonation_quality(samples, rate, bin_size, bins)
    pulse = _extract_pulse_envelope(samples, rate)
    duration = samples.size / float(rate)
    audio_rms = _audio_rms_envelope(samples, rate, PULSE_INTERVAL_SECONDS)
    return energy, flux, intonation, chroma, pulse, audio_rms, duration


def _estimate_intonation_quality(
    samples: np.ndarray,
    rate: int,
    bin_size: int,
    bins: int,
) -> np.ndarray:
    """Estimate pitched stability without forcing artistic intonation to A=440.

    The detector first learns the recording's own tuning offset, then scores
    stable harmonic centres relative to it. This cannot know which written note
    was intended, but it reliably down-ranks unclear landings and excessive
    pitch wandering while leaving normal violin vibrato largely untouched.
    """
    samples = np.asarray(samples, dtype=np.float32)
    result = np.full(max(0, int(bins)), 0.42, dtype=np.float64)
    if samples.size < 512 or rate <= 0 or bins <= 0:
        return result
    frame_size = min(2048, max(512, 2 ** int(math.floor(math.log2(max(512, bin_size))))))
    fft_size = frame_size * 2
    hop = max(256, frame_size // 2)
    window = np.hanning(frame_size).astype(np.float32)
    minimum_lag = max(2, int(rate / 1400.0))
    maximum_lag = min(fft_size - 2, int(rate / 160.0))
    observations: list[list[tuple[float, float]]] = []

    for index in range(bins):
        chunk = samples[index * bin_size : (index + 1) * bin_size]
        pitched: list[tuple[float, float]] = []
        if chunk.size >= frame_size:
            for position in range(0, chunk.size - frame_size + 1, hop):
                frame = chunk[position : position + frame_size].copy()
                frame -= float(np.mean(frame))
                rms = math.sqrt(float(np.mean(frame * frame)) + 1e-12)
                if rms < 0.002:
                    continue
                spectrum = np.fft.rfft(frame * window, n=fft_size)
                autocorrelation = np.fft.irfft(np.abs(spectrum) ** 2, n=fft_size)
                if autocorrelation[0] <= 1e-9 or maximum_lag <= minimum_lag:
                    continue
                local = autocorrelation[minimum_lag : maximum_lag + 1]
                lag_index = int(np.argmax(local)) + minimum_lag
                clarity = float(autocorrelation[lag_index] / autocorrelation[0])
                if clarity < 0.22:
                    continue
                lag = float(lag_index)
                left, centre, right = autocorrelation[lag_index - 1 : lag_index + 2]
                denominator = float(left - 2.0 * centre + right)
                if abs(denominator) > 1e-9:
                    lag += float(np.clip(0.5 * (left - right) / denominator, -0.5, 0.5))
                frequency = rate / max(1.0, lag)
                if not np.isfinite(frequency) or frequency <= 0:
                    continue
                midi = 69.0 + 12.0 * math.log2(frequency / 440.0)
                cents = (midi - round(midi)) * 100.0
                pitched.append((float(cents), clarity))
        observations.append(pitched)

    reliable = [
        cents
        for pitched in observations
        for cents, clarity in pitched
        if clarity >= 0.30
    ]
    tuning_offset = float(np.median(reliable)) if reliable else 0.0
    for index, pitched in enumerate(observations):
        if not pitched:
            continue
        deviations = np.asarray(
            [abs(cents - tuning_offset) for cents, _ in pitched], dtype=np.float64
        )
        deviations = np.minimum(deviations, 100.0 - deviations)
        clarities = np.asarray([clarity for _, clarity in pitched], dtype=np.float64)
        centred = np.exp(-((deviations / 28.0) ** 2))
        harmonic = np.clip((clarities - 0.20) / 0.45, 0.0, 1.0)
        result[index] = float(0.72 * np.mean(centred) + 0.28 * np.mean(harmonic))
    return np.clip(result, 0.0, 1.0)


def _create_proxy(video: Path, cache: Path, interval: float) -> Path:
    proxy = cache / "analysis_proxy.mp4"
    fps = 1.0 / interval
    command = [
        ffmpeg_executable(), "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(video), "-an", "-vf", f"fps={fps:.6f},scale='min(640,iw)':-2",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", str(proxy),
    ]
    subprocess.run(
        command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return proxy


def _tracking_model_paths() -> tuple[Path, Path]:
    root = Path(__file__).resolve().parent.parent / "models"
    return (
        root / "face_detection_yunet_2023mar.onnx",
        root / "face_recognition_sface_2021dec.onnx",
    )


def _instrument_action_from_edges(
    frame: np.ndarray,
    face: np.ndarray,
) -> tuple[float, float, float]:
    """Find violin/bow line evidence only in the anchored performer's zone.

    This is deliberately local to a detected face. It cannot jump to a second
    violinist's hands on the other side of an orchestral shot, which was the
    main failure mode of whole-frame motion tracking.
    """
    import cv2

    height, width = frame.shape[:2]
    face_x = float(face[0] + face[2] / 2.0)
    face_y = float(face[1] + face[3] / 2.0)
    face_width = max(4.0, float(face[2]))
    x0 = int(np.clip(face_x - 0.20 * face_width, 0, width - 1))
    x1 = int(np.clip(face_x + max(3.6 * face_width, 0.23 * width), x0 + 2, width))
    y0 = int(np.clip(face_y - 0.75 * face_width, 0, height - 1))
    y1 = int(np.clip(face_y + max(3.0 * face_width, 0.28 * height), y0 + 2, height))
    roi = frame[y0:y1, x0:x1]
    if roi.size < 64:
        return math.nan, math.nan, 0.0
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 55, 150, apertureSize=3)
    minimum = max(10, int(round(min(roi.shape[:2]) * 0.18)))
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180.0,
        threshold=max(9, minimum // 2),
        minLineLength=minimum,
        maxLineGap=max(3, minimum // 3),
    )
    if lines is None:
        return math.nan, math.nan, 0.0
    centres: list[tuple[float, float, float]] = []
    for raw in lines[:, 0, :]:
        lx0, ly0, lx1, ly1 = (float(value) for value in raw)
        dx, dy = lx1 - lx0, ly1 - ly0
        length = math.hypot(dx, dy)
        # Near-vertical microphone stands are abundant in concert footage and
        # are poor evidence for a violin, fingerboard, or bow.
        if length < minimum or abs(dx) < 0.28 * max(1.0, abs(dy)):
            continue
        centre_x = x0 + 0.5 * (lx0 + lx1)
        centre_y = y0 + 0.5 * (ly0 + ly1)
        if centre_x < face_x - 0.08 * face_width:
            continue
        centres.append((centre_x, centre_y, length))
    if not centres:
        return math.nan, math.nan, 0.0
    weights = np.asarray([item[2] for item in centres], dtype=np.float64)
    action_x = float(np.dot(weights, [item[0] for item in centres]) / weights.sum() / width)
    action_y = float(np.dot(weights, [item[1] for item in centres]) / weights.sum() / height)
    confidence = float(np.clip(weights.sum() / max(1.0, 1.4 * (x1 - x0)), 0.10, 1.0))
    return action_x, action_y, confidence


def _stable_track(
    values: np.ndarray,
    presence: np.ndarray,
    shot_changes: np.ndarray,
    default: float,
) -> np.ndarray:
    """Interpolate short misses and smooth within shots, never across an edit."""
    values = np.asarray(values, dtype=np.float64).copy()
    presence = np.asarray(presence, dtype=np.float64)
    cuts = np.asarray(shot_changes, dtype=np.float64) > 0.5
    if not values.size:
        return values
    valid = np.isfinite(values) & (presence > 0)
    detected = np.flatnonzero(valid)
    for left, right in zip(detected[:-1], detected[1:]):
        # With the high-rate tracking proxy this bridges only a short
        # tilt/occlusion, never a long interval where the subject is absent.
        if right - left <= 4 and not np.any(cuts[left + 1 : right + 1]):
            values[left : right + 1] = np.linspace(values[left], values[right], right - left + 1)
            valid[left : right + 1] = True

    output = np.full(values.size, default, dtype=np.float64)
    index = 0
    while index < values.size:
        if not valid[index]:
            index += 1
            continue
        end = index + 1
        while end < values.size and valid[end] and not cuts[end]:
            end += 1
        segment = values[index:end]
        median = np.asarray([
            np.median(segment[max(0, i - 2) : min(segment.size, i + 3)])
            for i in range(segment.size)
        ])
        state = float(median[0])
        output[index] = state
        for offset in range(1, median.size):
            delta = float(median[offset] - state)
            # Hold a stable virtual tripod inside a shot. Tiny detector changes
            # must not become visible camera movement 60 times per second.
            if abs(delta) < 0.035:
                delta = 0.0
            state += float(np.clip(0.20 * delta, -0.018, 0.018))
            output[index + offset] = state
        index = end
    return np.clip(output, 0.0, 1.0)


def _violinist_composition_x(
    face_x: float,
    face_y: float,
    face_width: float,
    frame_width: int,
    frame_height: int,
    motion_x: float = math.nan,
    motion_y: float = math.nan,
    motion_presence: float = 0.0,
) -> float:
    """Place the soloist's face left of centre and reserve room for their hands.

    In a conventional violin shot the fingerboard, left hand, bow contact point,
    and much of the bowing action lie to the *right in the image* of the
    performer's face.  Generic motion tracking used to follow equally strong
    movement on either side and could therefore centre an orchestral player's
    hands.  The face is now the identity anchor; motion can influence the crop
    only inside the plausible playing zone to its right and slightly below it.
    """
    face_x = float(np.clip(face_x, 0.0, 1.0))
    face_y = float(np.clip(face_y, 0.0, 1.0))
    face_width = max(0.0, float(face_width))
    crop_fraction = min(
        1.0,
        (max(1.0, float(frame_height)) * (9.0 / 16.0))
        / max(1.0, float(frame_width)),
    )
    face_half = face_width / 2.0
    safety_margin = max(0.018, 0.18 * face_width)
    max_right_shift = max(0.0, crop_fraction / 2.0 - face_half - safety_margin)

    # Even when hand motion is momentarily quiet, keep the face around the left
    # 38–42% of the portrait crop. The expected playing envelope is tied to
    # face scale so a close portrait cannot consume the room needed by the
    # fingerboard and bow hand.
    expected_playing_width = float(np.clip(2.15 * face_width, 0.085, 0.23))
    default_shift = min(
        max_right_shift,
        max(0.032, 0.22 * crop_fraction, 0.48 * expected_playing_width),
    )
    desired_shift = default_shift

    if motion_presence > 0.0 and np.isfinite(motion_x):
        horizontal = float(motion_x) - face_x
        vertical = float(motion_y) - face_y if np.isfinite(motion_y) else 0.18
        plausible_right_edge = min(0.34, 1.05 * crop_fraction)
        plausible_action = (
            -0.012 <= horizontal <= plausible_right_edge
            and -0.10 <= vertical <= 0.46
        )
        if plausible_action:
            # Centre between face and playing action, while the hard face-fit
            # bound guarantees that the complete face remains in frame.
            action_margin = max(0.018, 0.28 * face_width)
            envelope_left = face_x - face_half - safety_margin
            envelope_right = max(
                face_x + face_half + safety_margin,
                float(motion_x) + action_margin,
            )
            envelope_center = 0.5 * (envelope_left + envelope_right)
            desired_shift = max(
                default_shift * 0.65,
                envelope_center - face_x,
                0.64 * max(0.0, horizontal),
            )

    return float(np.clip(face_x + min(max_right_shift, desired_shift), 0.0, 1.0))


def _performer_focus_track(
    face_x: np.ndarray,
    face_y: np.ndarray,
    face_presence: np.ndarray,
    motion_x: np.ndarray,
    motion_y: np.ndarray,
    motion_presence: np.ndarray,
    shot_changes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep the confirmed performer framed when their face briefly disappears.

    Another detected face is never used as a fallback. Inside a camera shot we
    inherit the nearest confirmed position of the selected identity and allow a
    small move toward the local playing motion (usually bow, hands, and torso).
    If a wide shot contains no recognisable face at all, use one stable motion
    composition for the whole shot instead of falling back to the frame centre.
    """
    face_x = np.asarray(face_x, dtype=np.float64).copy()
    face_y = np.asarray(face_y, dtype=np.float64).copy()
    face_presence = np.asarray(face_presence, dtype=np.float64)
    motion_x = np.asarray(motion_x, dtype=np.float64)
    motion_y = np.asarray(motion_y, dtype=np.float64)
    motion_presence = np.asarray(motion_presence, dtype=np.float64)
    cuts = np.asarray(shot_changes, dtype=np.float64) > 0.5
    size = face_x.size
    if not size:
        return face_x, face_y

    combined_presence = face_presence.copy()
    confirmed = np.isfinite(face_x) & (face_presence > 0)
    global_x = float(np.median(face_x[confirmed])) if np.any(confirmed) else 0.5
    global_y = float(np.median(face_y[confirmed])) if np.any(confirmed) else 0.42
    starts = [0, *np.flatnonzero(cuts).tolist()]
    starts = sorted(set(index for index in starts if 0 <= index < size))
    ends = [*starts[1:], size]

    for start, end in zip(starts, ends):
        indices = np.arange(start, end)
        if not indices.size:
            continue
        shot_faces = indices[confirmed[start:end]]
        if shot_faces.size:
            # The camera composition is unchanged inside a shot, so the nearest
            # confirmed location is a stronger identity cue than any other face.
            for index in indices:
                if confirmed[index]:
                    continue
                nearest = int(shot_faces[np.argmin(np.abs(shot_faces - index))])
                anchor_x = float(face_x[nearest])
                anchor_y = float(face_y[nearest])
                if (
                    index < motion_x.size
                    and motion_presence[index] > 0
                    and np.isfinite(motion_x[index])
                    # raw face anchors already reserve space on their right for
                    # the violin. During a short face miss, inherit only motion
                    # inside that same playing zone; never chase unrelated hands
                    # on the other side of the shot.
                    and -0.08 <= float(motion_x[index]) - anchor_x <= 0.24
                    and (
                        not np.isfinite(motion_y[index])
                        or -0.18 <= float(motion_y[index]) - anchor_y <= 0.42
                    )
                ):
                    # A restrained lean toward local motion retains the playing
                    # hands without turning bow movement into camera shake.
                    face_x[index] = 0.72 * anchor_x + 0.28 * float(motion_x[index])
                    if np.isfinite(motion_y[index]):
                        face_y[index] = 0.70 * anchor_y + 0.30 * float(motion_y[index])
                else:
                    face_x[index], face_y[index] = anchor_x, anchor_y
                combined_presence[index] = 0.18
            continue

        # Do not select a background face when the confirmed identity is too
        # small for recognition. A robust per-shot motion crop is safer and, in
        # concert footage, naturally follows the soloist's bow and hands.
        valid_motion = (
            (indices < motion_x.size)
            & (motion_presence[indices] > 0)
            & np.isfinite(motion_x[indices])
        )
        # The first frame after an edit contains motion from two unrelated shots.
        if valid_motion.size:
            valid_motion[0] = False
        motion_indices = indices[valid_motion]
        if motion_indices.size:
            anchor_x = float(np.median(motion_x[motion_indices]))
            valid_y = motion_indices[np.isfinite(motion_y[motion_indices])]
            anchor_y = (
                float(np.median(motion_y[valid_y])) if valid_y.size else global_y
            )
            # Identity positions change across broadcast cameras, so this is a
            # broad guardrail, not a forced pan toward the previous shot.
            anchor_x = float(np.clip(anchor_x, global_x - 0.32, global_x + 0.32))
            anchor_y = float(np.clip(anchor_y, 0.24, 0.72))
            face_x[start:end] = anchor_x
            face_y[start:end] = anchor_y
            combined_presence[start:end] = 0.14

    return (
        _stable_track(face_x, combined_presence, cuts.astype(np.float64), 0.5),
        _stable_track(face_y, combined_presence, cuts.astype(np.float64), 0.42),
    )


def _visual_features(
    video: Path,
    cache: Path,
    interval: float,
    progress: Progress,
    reference_embeddings: list[np.ndarray] | None = None,
) -> tuple:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Не установлен OpenCV. Запустите setup.ps1") from exc

    progress("Создаю лёгкую копию для анализа движения и исполнителя…")
    proxy = _create_proxy(video, cache, interval)
    capture = cv2.VideoCapture(str(proxy))
    if not capture.isOpened():
        raise RuntimeError("OpenCV не смог открыть видео для анализа")
    proxy_fps = capture.get(cv2.CAP_PROP_FPS) or (1.0 / interval)
    detector_path, recognizer_path = _tracking_model_paths()
    detector = recognizer = None
    if detector_path.exists():
        detector = cv2.FaceDetectorYN.create(
            str(detector_path), "", (320, 180), 0.40, 0.3, 5000
        )
    if recognizer_path.exists():
        recognizer = cv2.FaceRecognizerSF.create(str(recognizer_path), "")
    from .performer import BodyDetector
    try:
        body_detector = BodyDetector()
    except cv2.error:
        body_detector = None
        progress("Модель позы не найдена; разрешено только подтверждённое эталоном лицо")
    if detector is None:
        progress("Современная модель лица не найдена; используется безопасное статичное кадрирование")
    motion: list[float] = []
    motion_focus_x: list[float] = []
    motion_focus_y: list[float] = []
    motion_focus_presence: list[float] = []
    sharpness: list[float] = []
    frame_detections: list[list[dict]] = []
    frame_bodies: list[list[dict]] = []
    identity_clusters: list[dict] = []
    shot_changes: list[float] = []
    previous: np.ndarray | None = None
    previous_small: np.ndarray | None = None
    previous_hist: np.ndarray | None = None
    frame_index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape
        small = cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA)
        histogram = cv2.calcHist([small], [0], None, [32], [0, 256])
        cv2.normalize(histogram, histogram)
        is_cut = False
        if previous_small is not None and previous_hist is not None:
            shot_difference = float(cv2.absdiff(small, previous_small).mean() / 255.0)
            correlation = float(cv2.compareHist(previous_hist, histogram, cv2.HISTCMP_CORREL))
            is_cut = shot_difference > 0.16 or (shot_difference > 0.105 and correlation < 0.82)
        sharpness.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
        detections: list[dict] = []
        faces = None
        face_due = frame_index % 2 == 0 or is_cut
        if detector is not None and face_due:
            detector.setInputSize((width, height))
            _, faces = detector.detect(frame)
            if faces is not None:
                for face in faces:
                    area = float(face[2] * face[3] / max(1.0, width * height))
                    item = {
                        "x": float((face[0] + face[2] / 2) / width),
                        "y": float((face[1] + face[3] / 2) / height),
                        "area": area,
                        "width": float(face[2] / width),
                        "edge_risk": bool(
                            face[0] <= 2
                            or face[1] <= 2
                            or face[0] + face[2] >= width - 2
                            or face[1] + face[3] >= height - 2
                        ),
                        "cluster": -1,
                    }
                    # Recognition is unreliable for tiny background faces. They
                    # may still be recorded, but never choose the tracked identity.
                    if recognizer is not None and area >= 0.00045 and frame_index % 5 == 0:
                        try:
                            aligned = recognizer.alignCrop(frame, face)
                            feature = recognizer.feature(aligned).flatten().astype(np.float32)
                            feature /= float(np.linalg.norm(feature)) + 1e-9
                        except cv2.error:
                            feature = None
                        if feature is not None:
                            similarities = [
                                float(np.dot(feature, cluster["centroid"]))
                                for cluster in identity_clusters
                            ]
                            best = int(np.argmax(similarities)) if similarities else -1
                            if best < 0 or similarities[best] < 0.40:
                                identity_clusters.append({
                                    "features": [], "centroid": feature,
                                    "frames": set(), "area": 0.0,
                                })
                                best = len(identity_clusters) - 1
                            cluster = identity_clusters[best]
                            cluster["features"].append(feature)
                            cluster["centroid"] = np.mean(cluster["features"], axis=0)
                            cluster["centroid"] /= float(np.linalg.norm(cluster["centroid"])) + 1e-9
                            cluster["frames"].add(frame_index)
                            cluster["area"] += area
                            item["cluster"] = best
                            item["feature"] = feature
                    detections.append(item)
        elif frame_detections and not is_cut:
            detections = [dict(item) for item in frame_detections[-1]]

        if frame_detections and frame_index % 5:
            for item in detections:
                neighbours = [old for old in frame_detections[-1]
                              if old["cluster"] >= 0
                              and abs(item["x"] - old["x"]) < 0.035
                              and abs(item["y"] - old["y"]) < 0.045
                              and 0.65 < item["width"] / max(1e-6, old["width"]) < 1.55]
                if neighbours:
                    old = min(neighbours, key=lambda old: abs(item["x"] - old["x"]) + abs(item["y"] - old["y"]))
                    item["cluster"] = old["cluster"]

        # Body inference is sparse; shot-local interpolation below reuses its
        # anchors. Seated orchestra members and a standing conductor are not
        # interchangeable with a standing, violin-playing soloist.
        bodies = []
        if body_detector is not None and (is_cut or frame_index % max(1, int(round(proxy_fps * 2))) == 0):
            bodies = body_detector.detect(frame)
        frame_bodies.append(bodies)

        motion_x = motion_y = math.nan
        motion_confidence = 0.0
        motion_value = 0.0
        if previous is not None:
            difference = cv2.absdiff(gray, previous)
            difference = cv2.GaussianBlur(difference, (5, 5), 0)
            threshold = max(12.0, float(np.percentile(difference, 82)))
            weights = np.maximum(difference.astype(np.float32) - threshold, 0.0)
            total = float(weights.sum())
            motion_value = float(difference.mean())
            if total > width * height * 0.15:
                # Find the most active portrait-width region, not the average of
                # the whole orchestra. Vertical weighting favours faces, hands,
                # bows, and torsos over subtitles or movement along the floor.
                rows_normalized = np.linspace(0.0, 1.0, height)
                vertical_weight = np.exp(
                    -0.5 * ((rows_normalized - 0.48) / 0.32) ** 2
                ).astype(np.float32)
                localized = weights * vertical_weight[:, None]
                columns = localized.sum(axis=0)
                portrait_width = min(width, max(8, int(round(height * 9.0 / 16.0))))
                window_energy = np.convolve(
                    columns, np.ones(portrait_width, dtype=np.float32), mode="valid"
                )
                centers = (
                    np.arange(window_energy.size, dtype=np.float64)
                    + portrait_width / 2.0
                ) / max(1.0, float(width))
                # Only a mild centre prior: it resolves noisy ties without
                # dragging an intentionally off-centre soloist into empty space.
                centre_prior = 0.78 + 0.22 * np.exp(
                    -0.5 * ((centers - 0.5) / 0.22) ** 2
                )
                left = int(np.argmax(window_energy * centre_prior))
                motion_x = float(centers[left])
                region = localized[:, left : left + portrait_width]
                region_total = float(region.sum())
                if region_total > 0:
                    motion_y = float(
                        np.dot(np.arange(height), region.sum(axis=1))
                        / region_total
                        / max(1.0, float(height))
                    )
                motion_confidence = float(
                    np.clip(region_total / max(1.0, width * height * 3.0), 0.08, 1.0)
                )
        motion.append(motion_value)
        motion_focus_x.append(motion_x)
        motion_focus_y.append(motion_y)
        motion_focus_presence.append(motion_confidence)
        # Record action evidence next to each face after the whole-frame motion
        # pass. The second pass can then choose only the confirmed performer.
        for item, face in zip(detections, faces if faces is not None else []):
            if item["area"] < 0.004:
                item["instrument_x"] = math.nan
                item["instrument_y"] = math.nan
                item["instrument_presence"] = 0.0
                continue
            line_x, line_y, line_presence = _instrument_action_from_edges(frame, face)
            item["instrument_x"] = line_x
            item["instrument_y"] = line_y
            item["instrument_presence"] = line_presence
        frame_detections.append(detections)
        previous = gray

        shot_changes.append(1.0 if is_cut else 0.0)
        previous_small, previous_hist = small, histogram
        frame_index += 1
        if frame_index % 600 == 0:
            progress(f"Проанализировано примерно {frame_index * interval / 60:.1f} мин")
    capture.release()
    duration = frame_index / proxy_fps if proxy_fps else frame_index * interval

    significant_cluster_ids = [
        index for index, cluster in enumerate(identity_clusters)
        if len(cluster["frames"]) >= 2 and cluster["area"] >= 0.025
    ]
    significant_clusters = [identity_clusters[index] for index in significant_cluster_ids]
    target_cluster = None
    reference_vectors = []
    for raw in reference_embeddings or []:
        vector = np.asarray(raw, dtype=np.float32).flatten()
        norm = float(np.linalg.norm(vector))
        if vector.size and norm > 1e-9:
            reference_vectors.append(vector / norm)
    reference_profile_used = bool(reference_vectors)
    identity_reference_score = 0.0
    if significant_clusters and reference_vectors:
        cluster_scores = {
            index: max(
                float(np.dot(identity_clusters[index]["centroid"], reference))
                for reference in reference_vectors
            )
            for index in significant_cluster_ids
        }
        target_cluster_id = max(cluster_scores, key=cluster_scores.get)
        identity_reference_score = float(cluster_scores[target_cluster_id])
        if identity_reference_score >= 0.32:
            target_cluster = identity_clusters[target_cluster_id]
        else:
            target_cluster_id = -1
    else:
        target_cluster_id = -1
    target_embedding = (
        np.asarray(target_cluster["centroid"], dtype=np.float32).copy()
        if target_cluster is not None else None
    )

    raw_x = np.full(frame_index, np.nan, dtype=np.float64)
    raw_y = np.full(frame_index, np.nan, dtype=np.float64)
    face_presence = np.zeros(frame_index, dtype=np.float64)
    subject_detected = np.zeros(frame_index, dtype=np.float64)
    face_edge_risk = np.zeros(frame_index, dtype=np.float64)
    portrait_safe = np.zeros(frame_index, dtype=np.float64)
    portrait_fit = np.zeros(frame_index, dtype=np.float64)
    performance_fit = np.zeros(frame_index, dtype=np.float64)
    target_face_width = np.zeros(frame_index, dtype=np.float64)
    target_action_x = np.full(frame_index, np.nan, dtype=np.float64)
    target_action_y = np.full(frame_index, np.nan, dtype=np.float64)
    target_action_presence = np.zeros(frame_index, dtype=np.float64)
    visible_frames = 0
    edge_risk_frames = 0
    portrait_safe_frames = 0
    portrait_fit_frames = 0
    performance_fit_frames = 0
    # Choose a body only with independent standing + violin-posture evidence.
    # An unknown face is NOT promoted to the soloist just to fill the quota.
    body_anchors: dict[int, dict] = {}
    body_by_frame: dict[int, dict] = {}
    cuts = np.asarray(shot_changes) > 0.5
    boundaries = sorted(set([0, *np.flatnonzero(cuts).tolist(), frame_index]))
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        tracks: list[dict] = []
        for index in range(left, right):
            for body in frame_bodies[index]:
                if body["standing"] < 0.52 or body["violin"] < 0.12 or body["soloist"] < 0.095:
                    continue
                matching_faces = [item for item in frame_detections[index]
                                  if item.get("feature") is not None
                                  and abs(item["x"] - body["x"]) < max(0.035, body["width"] * 1.2)
                                  and abs(item["y"] - body["y"]) < 0.07]
                body["reference_score"] = max(
                    (float(np.dot(item["feature"], reference)) for item in matching_faces for reference in reference_vectors),
                    default=0.0,
                )
                neighbours = [track for track in tracks
                              if abs(track["last"]["x"] - body["x"]) < 0.085
                              and abs(track["last"]["y"] - body["y"]) < 0.13]
                track = min(neighbours, key=lambda value: abs(value["last"]["x"] - body["x"])) if neighbours else None
                if track is None:
                    track = {"last": body, "anchors": {}}
                    tracks.append(track)
                if index not in track["anchors"] or body["soloist"] > track["anchors"][index]["soloist"]:
                    track["anchors"][index] = body
                track["last"] = body
        if tracks:
            # Consensus over the shot beats a one-frame false standing pose.
            winner = max(tracks, key=lambda track: sum(
                body["soloist"] * (1.0 + 2.0 * max(0.0, body.get("reference_score", 0.0) - 0.28))
                for body in track["anchors"].values()
            ))
            required = min(2, max(1, int(math.ceil((right - left) / max(1.0, proxy_fps * 2.0)))))
            if len(winner["anchors"]) >= required:
                body_anchors.update(winner["anchors"])
        anchors = [index for index in body_anchors if left <= index < right]
        if not anchors:
            continue
        for index in range(left, right):
            nearest = min(anchors, key=lambda anchor: abs(index - anchor))
            # A pose cannot legitimise a long, unobserved stretch. Short face
            # misses are safe; a source cut or eight-second absence is not.
            if abs(index - nearest) * interval <= 2.0:
                body_by_frame[index] = body_anchors[nearest]
    if body_anchors:
        progress(f"Стоящий скрипач подтверждён по позе в {len(body_anchors)} обзорных кадрах")
    soloist_evidence = np.zeros(frame_index, dtype=np.float64)
    for index, detections in enumerate(frame_detections):
        body = body_by_frame.get(index)
        if body is not None:
            # Match the face to THIS body's head, never to the largest face.
            nearby = [item for item in detections
                      if abs(item["x"] - body["x"]) < max(0.035, body["width"] * 1.2)
                      and abs(item["y"] - body["y"]) < max(0.065, body["torso"] * 0.65)]
            target = dict(min(nearby, key=lambda item: abs(item["x"] - body["x"]) + abs(item["y"] - body["y"]))) if nearby else {
                "x": body["x"], "y": body["y"], "width": body["width"],
                "area": body["width"] ** 2 * width / max(1, height),
                "edge_risk": False, "cluster": -1,
            }
            if body["hands"]:
                hands = np.asarray(body["hands"])
                target["instrument_x"] = float(np.max(hands[:, 0]))
                target["instrument_y"] = float(np.mean(hands[:, 1]))
                target["instrument_presence"] = float(body["confidence"])
            choices = [target]
            soloist_evidence[index] = float(body["soloist"])
        elif target_cluster_id >= 0:
            choices = [item for item in detections if item["cluster"] == target_cluster_id]
        elif reference_profile_used:
            scored = [
                (
                    max(float(np.dot(item["feature"], reference)) for reference in reference_vectors),
                    item,
                )
                for item in detections
                if item.get("feature") is not None
            ]
            if scored:
                frame_score, frame_target = max(scored, key=lambda pair: pair[0])
                identity_reference_score = max(identity_reference_score, float(frame_score))
                choices = [frame_target] if frame_score >= 0.32 else []
            else:
                choices = []
        else:
            # A large/frequent face is not proof of identity. With no portrait
            # references, only independently confirmed standing-player poses
            # above may establish the soloist.
            choices = []
        if not choices:
            continue
        target = max(
            choices,
            key=lambda item: item["area"] / (1.0 + 0.3 * abs(item["x"] - 0.5)),
        )
        face_x = float(target["x"])
        target_y = float(target["y"])
        line_x = float(target.get("instrument_x", math.nan))
        line_y = float(target.get("instrument_y", math.nan))
        line_presence = float(target.get("instrument_presence", 0.0))
        generic_x = float(motion_focus_x[index]) if index < len(motion_focus_x) else math.nan
        generic_y = float(motion_focus_y[index]) if index < len(motion_focus_y) else math.nan
        generic_presence = (
            float(motion_focus_presence[index])
            if index < len(motion_focus_presence) else 0.0
        )
        if line_presence > 0.0 and np.isfinite(line_x):
            action_x = line_x
            action_y = line_y
            action_presence = max(line_presence, 0.45 * generic_presence)
        elif (
            generic_presence > 0.0
            and np.isfinite(generic_x)
            and -0.012 <= generic_x - face_x <= 0.34
        ):
            action_x, action_y, action_presence = generic_x, generic_y, 0.55 * generic_presence
        else:
            action_x = action_y = math.nan
            action_presence = 0.0
        target_action_x[index] = action_x
        target_action_y[index] = action_y
        target_action_presence[index] = action_presence
        target_x = _violinist_composition_x(
            face_x,
            target_y,
            float(target["width"]),
            width,
            height,
            action_x, action_y, action_presence,
        )
        raw_x[index], raw_y[index] = target_x, target_y
        target_face_width[index] = float(target["width"])
        face_presence[index] = min(1.0, target["area"] * 12.0)
        subject_detected[index] = 1.0
        visible_frames += 1
        if target["edge_risk"]:
            edge_risk_frames += 1
            face_edge_risk[index] = 1.0
        crop_fraction = min(1.0, (height * (9.0 / 16.0)) / max(1.0, width))
        # Keep two different concepts.  `portrait_fit` is the hard safety gate:
        # the complete detected face plus a small tracking allowance physically
        # fits in a full-screen 9:16 crop.  `portrait_safe` is deliberately more
        # demanding and remains useful as a quality/ranking signal, but must not
        # reject an otherwise complete close-up merely for lacking a huge halo.
        fit_margin = max(0.012, 0.18 * float(target["width"]))
        if (
            not target["edge_risk"]
            and float(target["width"]) + 2.0 * fit_margin <= crop_fraction
        ):
            portrait_fit_frames += 1
            portrait_fit[index] = 1.0
        face_margin = max(0.035, 0.60 * float(target["width"]))
        if (
            not target["edge_risk"]
            and float(target["width"]) + 2.0 * face_margin <= crop_fraction
        ):
            portrait_safe_frames += 1
            portrait_safe[index] = 1.0

        # Validate the complete performance envelope, not only the face. The
        # face is the identity anchor; plausible motion to its image-right is
        # treated as the soloist's fingerboard/bow zone. When motion is quiet,
        # reserve a conservative face-scale-dependent playing zone instead of
        # centring empty stage space.
        face_width_value = float(target["width"])
        envelope_margin = max(0.016, 0.20 * face_width_value)
        envelope_left = face_x - 0.5 * face_width_value - envelope_margin
        envelope_right = face_x + 0.5 * face_width_value + envelope_margin
        action_value = (
            float(target_action_x[index])
        )
        action_y_value = (
            float(target_action_y[index])
        )
        action_confidence = (
            float(target_action_presence[index])
        )
        plausible_action = (
            action_confidence > 0.0
            and np.isfinite(action_value)
            and -0.012 <= action_value - face_x <= min(0.34, 1.05 * crop_fraction)
            and (
                not np.isfinite(action_y_value)
                or -0.10 <= action_y_value - target_y <= 0.46
            )
        )
        if plausible_action:
            action_margin = max(0.020, 0.30 * face_width_value)
            envelope_right = max(envelope_right, action_value + action_margin)
        else:
            expected_action = face_x + float(np.clip(
                2.15 * face_width_value, 0.085, 0.23
            ))
            envelope_right = max(
                envelope_right,
                expected_action + max(0.014, 0.18 * face_width_value),
            )
        crop_left = target_x - crop_fraction / 2.0
        crop_right = target_x + crop_fraction / 2.0
        if (
            not target["edge_risk"]
            and envelope_right - envelope_left <= crop_fraction * 0.96
            and envelope_left >= crop_left - 0.006
            and envelope_right <= crop_right + 0.006
        ):
            performance_fit_frames += 1
            performance_fit[index] = 1.0

    shot_array = np.asarray(shot_changes, dtype=np.float64)
    presence_array = np.asarray(face_presence, dtype=np.float64)
    # Concert broadcasts often cut between two visually similar close-up
    # cameras. Histogram-based cut detection can miss that, but an impossible
    # one-frame jump of the same identity is unambiguous. Reset the virtual
    # camera at the edit instead of slowly panning across the performer's face.
    for index in range(1, frame_index):
        if (
            np.isfinite(raw_x[index - 1])
            and np.isfinite(raw_x[index])
            and abs(raw_x[index] - raw_x[index - 1]) > 0.18
        ):
            shot_array[index] = 1.0
    focus_x, focus_y = _performer_focus_track(
        raw_x,
        raw_y,
        presence_array,
        target_action_x,
        target_action_y,
        target_action_presence,
        shot_array,
    )
    # Smooth only the presentation scale. Identity visibility itself remains
    # available as subject_visibility for rejecting cutaway-heavy excerpts.
    render_presence = _smooth(presence_array, 3)
    subject_visibility = visible_frames / max(1, frame_index)
    partial_face_ratio = edge_risk_frames / max(1, visible_frames)
    portrait_safe_ratio = portrait_safe_frames / max(1, visible_frames)
    portrait_fit_ratio = portrait_fit_frames / max(1, visible_frames)
    performance_fit_ratio = performance_fit_frames / max(1, visible_frames)
    return (
        np.asarray(motion), np.asarray(sharpness), render_presence,
        focus_x, focus_y, shot_array, subject_detected, face_edge_risk,
        portrait_safe, portrait_fit, performance_fit, target_face_width,
        duration, subject_visibility,
        partial_face_ratio, portrait_safe_ratio, portrait_fit_ratio,
        performance_fit_ratio,
        len(significant_clusters), target_embedding,
        target_action_x, target_action_y, target_action_presence,
        identity_reference_score, reference_profile_used, soloist_evidence,
    )


def _align(values: np.ndarray, length: int, fill: float = 0.0) -> np.ndarray:
    if length <= 0:
        return np.zeros(0)
    if not values.size:
        return np.full(length, fill, dtype=np.float64)
    if values.size == length:
        return values.astype(np.float64)
    old_x = np.linspace(0.0, 1.0, values.size)
    new_x = np.linspace(0.0, 1.0, length)
    return np.interp(new_x, old_x, values).astype(np.float64)


def audio_fingerprint(
    timeline: Timeline,
    start: float,
    end: float,
) -> list[float]:
    """Build a compact, encoding-resistant fingerprint of a musical excerpt.

    Four ordered chroma summaries distinguish nearby phrases in the same key;
    resampled energy/attack contours distinguish repetitions with different
    articulation. The vector is intentionally small enough to store in the
    library JSON and compare before downloading another final section.
    """
    interval = max(0.05, float(timeline.interval))
    left = max(0, int(math.floor(max(0.0, float(start)) / interval)))
    right = max(left + 1, int(math.ceil(max(float(start), float(end)) / interval)))
    chroma = np.asarray(timeline.chroma, dtype=np.float64)
    if chroma.ndim != 2 or chroma.shape[1] != 12 or not chroma.size:
        return []
    right = min(right, chroma.shape[0])
    if right <= left:
        return []
    chroma_segment = np.nan_to_num(chroma[left:right], nan=0.0)
    chroma_features: list[float] = []
    for quarter in np.array_split(chroma_segment, 4):
        summary = np.mean(quarter, axis=0) if quarter.size else np.zeros(12)
        summary /= float(np.linalg.norm(summary)) + 1e-9
        chroma_features.extend(summary.tolist())

    contour_features: list[float] = []
    for values in (timeline.energy, timeline.flux):
        segment = np.asarray(values, dtype=np.float64)[left:right]
        segment = robust_normalize(np.nan_to_num(segment, nan=0.0))
        if not segment.size:
            sampled = np.zeros(8, dtype=np.float64)
        elif segment.size == 1:
            sampled = np.full(8, float(segment[0]))
        else:
            sampled = np.interp(
                np.linspace(0.0, 1.0, 8),
                np.linspace(0.0, 1.0, segment.size),
                segment,
            )
        contour_features.extend(sampled.tolist())
    vector = np.asarray([*chroma_features, *contour_features], dtype=np.float64)
    vector /= float(np.linalg.norm(vector)) + 1e-9
    return [round(float(value), 5) for value in vector]


def audio_fingerprints_match(
    left: list[float],
    right: list[float],
    threshold: float = 0.965,
) -> bool:
    """Return whether two stored fingerprint vectors describe the same excerpt."""
    first = np.asarray(left, dtype=np.float64)
    second = np.asarray(right, dtype=np.float64)
    if first.size < 16 or first.shape != second.shape:
        return False
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denominator <= 1e-9:
        return False
    return float(np.dot(first, second) / denominator) >= float(threshold)


def analyze_video(
    video: Path,
    cache: Path,
    config: AnalysisConfig,
    progress: Progress = print,
    reference_embeddings: list[np.ndarray] | None = None,
    *,
    audio_timeline: Timeline | None = None,
) -> tuple[Timeline, list[Candidate]]:
    cache.mkdir(parents=True, exist_ok=True)
    interval = config.sample_interval_seconds
    tracking_interval = min(interval, 0.2)
    if audio_timeline is None:
        progress("Анализирую динамику музыки…")
        energy, flux, intonation, chroma, pulse, audio_rms, audio_duration = _extract_audio_features(
            video, cache, interval, progress
        )
    else:
        energy, flux, intonation = (np.asarray(getattr(audio_timeline, key)) for key in ("energy", "flux", "intonation"))
        chroma, pulse = np.asarray(audio_timeline.chroma), np.asarray(audio_timeline.pulse)
        audio_rms = np.asarray(audio_timeline.audio_rms)
        audio_duration = audio_timeline.duration
    (
        motion, sharpness, tracking_faces, focus_x, focus_y, shot_changes,
        subject_detected, face_edge_risk, portrait_safe, portrait_fit,
        performance_fit, face_width,
        visual_duration, subject_visibility, partial_face_ratio,
        portrait_safe_ratio, portrait_fit_ratio, performance_fit_ratio,
        identity_clusters, subject_embedding,
        action_x, action_y, action_presence,
        identity_reference_score, reference_profile_used, soloist_evidence,
    ) = _visual_features(
        video, cache, tracking_interval, progress, reference_embeddings
    )
    duration = max(audio_duration, visual_duration)
    length = max(1, int(math.ceil(duration / interval)))
    energy = _align(energy, length)
    flux = _align(flux, length)
    intonation = _align(intonation, length, fill=0.5)
    if chroma.shape[0] != length:
        chroma = np.column_stack([
            _align(chroma[:, pitch_class], length)
            for pitch_class in range(12)
        ])
    motion = _align(motion, length)
    sharpness = _align(sharpness, length)
    faces = _align(tracking_faces, length)

    timeline = Timeline(
        interval=interval,
        duration=duration,
        energy=energy.tolist(), flux=flux.tolist(), motion=motion.tolist(),
        sharpness=sharpness.tolist(), face_presence=faces.tolist(),
        focus_x=focus_x.tolist(), focus_y=focus_y.tolist(),
        intonation=intonation.tolist(),
        shot_changes=shot_changes.tolist(),
        subject_visibility=round(float(subject_visibility), 4),
        identity_clusters=identity_clusters,
        identity_reference_score=round(float(identity_reference_score), 4),
        reference_profile_used=bool(reference_profile_used),
        focus_interval=tracking_interval,
        focus_presence=tracking_faces.tolist(),
        partial_face_ratio=round(float(partial_face_ratio), 4),
        portrait_safe_ratio=round(float(portrait_safe_ratio), 4),
        portrait_fit_ratio=round(float(portrait_fit_ratio), 4),
        subject_detected=subject_detected.tolist(),
        face_edge_risk=face_edge_risk.tolist(),
        portrait_safe=portrait_safe.tolist(),
        portrait_fit=portrait_fit.tolist(),
        performance_fit_ratio=round(float(performance_fit_ratio), 4),
        performance_fit=performance_fit.tolist(),
        face_width=face_width.tolist(),
        chroma=chroma.tolist(),
        action_x=action_x.tolist(),
        action_y=action_y.tolist(),
        action_presence=action_presence.tolist(),
        pulse_interval=PULSE_INTERVAL_SECONDS,
        pulse=pulse.tolist(),
        audio_rms=audio_rms.tolist(),
        soloist_evidence=soloist_evidence.tolist(),
        subject_selection="reference_or_standing_violinist_v1",
    )
    # Runtime-only identity evidence lets one processing run compare several
    # candidate excerpts. It is deliberately excluded from timeline.json.
    timeline._subject_embedding = subject_embedding
    candidates = select_candidates(timeline, config)
    timeline.save(cache / "timeline.json")
    (cache / "candidates.json").write_text(
        json.dumps([asdict(item) for item in candidates], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return timeline, candidates


def slice_timeline(timeline: Timeline, start: float, end: float) -> Timeline:
    """Time-correct reuse of whole-source audio/tracking in a short window.

    Sampling the original grid rather than slicing integer indices also handles
    fractional section starts. All render coordinates remain relative to the
    downloaded section; musical features are never recomputed per candidate.
    """
    start = max(0.0, float(start))
    end = min(float(timeline.duration), float(end))
    data = asdict(timeline)
    data["duration"] = max(0.0, end - start)
    visual_keys = {"focus_x", "focus_y", "shot_changes", "focus_presence",
                   "subject_detected", "face_edge_risk", "portrait_safe", "portrait_fit",
                   "performance_fit", "face_width", "action_x", "action_y", "action_presence",
                   "soloist_evidence"}
    discrete = {"shot_changes", "subject_detected", "face_edge_risk", "portrait_safe",
                "portrait_fit", "performance_fit"}
    for key, values in data.copy().items():
        if not isinstance(values, list) or not values:
            continue
        interval = (timeline.focus_interval or timeline.interval) if key in visual_keys else timeline.interval
        if key in {"pulse", "audio_rms"}:
            interval = timeline.pulse_interval
        positions = (start + np.arange(max(1, int(math.ceil((end - start) / interval)))) * interval) / interval
        array = np.asarray(values)
        if key in discrete:
            sampled = array[np.minimum(positions.astype(int), len(array) - 1)]
        elif array.ndim == 2:
            sampled = np.column_stack([np.interp(positions, np.arange(len(array)), array[:, column])
                                       for column in range(array.shape[1])])
        else:
            sampled = np.interp(positions, np.arange(len(array)), array)
        data[key] = sampled.tolist()
    if data["shot_changes"]:
        data["shot_changes"][0] = 0.0
    data["subject_visibility"] = float(np.mean(data["subject_detected"])) if data["subject_detected"] else 0.0
    result = Timeline(**data)
    result._subject_embedding = getattr(timeline, "_subject_embedding", None)
    return result


def analyze_audio_only(
    audio: Path, cache: Path, config: AnalysisConfig, progress: Progress = print
) -> tuple[Timeline, list[Candidate]]:
    """Scout musical highlights from a lightweight remote audio stream."""
    cache.mkdir(parents=True, exist_ok=True)
    interval = config.sample_interval_seconds
    progress("Ищу музыкальные пики по лёгкой аудиокопии…")
    energy, flux, intonation, chroma, pulse, audio_rms, duration = _extract_audio_features(
        audio, cache, interval, progress
    )
    if duration <= 0:
        raise RuntimeError("Не удалось прочитать аудиодорожку для экономного анализа")
    length = max(1, int(math.ceil(duration / interval)))
    energy = _align(energy, length)
    flux = _align(flux, length)
    intonation = _align(intonation, length, fill=0.5)
    if chroma.shape[0] != length:
        chroma = np.column_stack([
            _align(chroma[:, pitch_class], length)
            for pitch_class in range(12)
        ])
    zeros = np.zeros(length, dtype=np.float64)
    timeline = Timeline(
        interval=interval,
        duration=duration,
        energy=energy.tolist(),
        flux=flux.tolist(),
        motion=zeros.tolist(),
        sharpness=zeros.tolist(),
        face_presence=zeros.tolist(),
        focus_x=np.full(length, 0.5).tolist(),
        focus_y=np.full(length, 0.45).tolist(),
        intonation=intonation.tolist(),
        chroma=chroma.tolist(),
        pulse_interval=PULSE_INTERVAL_SECONDS,
        pulse=pulse.tolist(),
        audio_rms=audio_rms.tolist(),
    )
    candidates = select_candidates(timeline, config)
    timeline.save(cache / "audio_timeline.json")
    (cache / "audio_candidates.json").write_text(
        json.dumps([asdict(item) for item in candidates], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return timeline, candidates


def select_candidates(timeline: Timeline, config: AnalysisConfig) -> list[Candidate]:
    interval = timeline.interval
    energy = robust_normalize(np.asarray(timeline.energy))
    flux = robust_normalize(np.asarray(timeline.flux))
    motion = robust_normalize(np.asarray(timeline.motion))
    sharpness = robust_normalize(np.asarray(timeline.sharpness))
    faces = robust_normalize(np.asarray(timeline.face_presence))
    n = min(map(len, [energy, flux, motion, sharpness, faces]))
    intonation = (
        _align(np.asarray(timeline.intonation, dtype=np.float64), n, fill=0.5)
        if timeline.intonation else np.full(n, 0.5, dtype=np.float64)
    )
    intonation = np.clip(intonation, 0.0, 1.0)
    chroma_raw = np.asarray(timeline.chroma, dtype=np.float64)
    if chroma_raw.ndim == 2 and chroma_raw.shape[1] == 12 and chroma_raw.size:
        chroma = np.column_stack([
            _align(chroma_raw[:, pitch_class], n)
            for pitch_class in range(12)
        ])
    else:
        chroma = np.zeros((n, 12), dtype=np.float64)
    if config.adaptive_duration:
        minimum_seconds = max(19.0, float(config.min_clip_length_seconds))
        maximum_seconds = max(minimum_seconds, float(config.max_clip_length_seconds))
        # Two-second choices are fine-grained enough to find a cadence while
        # keeping a long concert inexpensive to scout.
        duration_seconds = list(np.arange(minimum_seconds, maximum_seconds + 0.1, 2.0))
        if not duration_seconds or duration_seconds[-1] < maximum_seconds - 0.25:
            duration_seconds.append(maximum_seconds)
    else:
        duration_seconds = [max(19.0, 2.0 * interval, float(config.clip_length_seconds))]
    windows = sorted({max(2, int(round(value / interval))) for value in duration_seconds})
    minimum_window = min(windows)
    if n <= minimum_window:
        end = min(timeline.duration, max(duration_seconds))
        return [Candidate(1, 0.0, end, 50.0, ["лучший доступный фрагмент"], {})]

    energy_s = _smooth(energy, 5)
    flux_s = _smooth(flux, 3)
    motion_s = _smooth(motion, 5)
    composite = (
        0.38 * energy_s
        + 0.24 * flux_s
        + 0.15 * motion_s
        + 0.08 * sharpness
        + 0.05 * faces
        + 0.10 * intonation
    )
    first_index = max(0, int(config.skip_intro_seconds / interval))
    source_end = int((timeline.duration - config.skip_outro_seconds) / interval)
    start_step = max(1, int(round(1.0 / interval)))
    boundary_radius = max(1, int(round(1.5 / interval)))
    scored: list[tuple[float, int, int, dict[str, float]]] = []
    for window in windows:
        last_index = min(n - window, source_end - window)
        if last_index < first_index:
            continue
        duration = window * interval
        if duration < 19.0:
            duration_quality = float(np.clip(0.75 + 0.25 * (duration - 15.0) / 5.0, 0.55, 1.0))
        elif duration <= 22.0:
            duration_quality = 1.0
        elif duration <= 30.0:
            duration_quality = 0.96
        elif duration <= 38.0:
            duration_quality = 0.90
        else:
            duration_quality = float(np.clip(0.90 - 0.22 * (duration - 38.0) / 7.0, 0.62, 0.90))
        for start in range(first_index, last_index + 1, start_step):
            end = start + window
            segment = composite[start:end]
            thirds = max(1, window // 3)
            first_bins = max(1, min(window, int(round(1.0 / interval))))
            hook_bins = max(1, min(window, int(round(3.0 / interval))))
            first_second = float(
                0.45 * np.mean(segment[:first_bins])
                + 0.35 * np.max(flux_s[start : start + first_bins])
                + 0.20 * np.max(energy_s[start : start + first_bins])
            )
            hook = float(np.mean(segment[:hook_bins]))
            activity = float(np.mean(segment))
            active_share = float(np.mean(segment >= 0.28))
            quiet_share = float(np.mean(segment < 0.14))
            peak = float(np.percentile(energy_s[start:end], 88))
            novelty = float(np.mean(flux_s[start:end]))
            visual = float(
                0.55 * np.mean(motion_s[start:end])
                + 0.30 * np.mean(sharpness[start:end])
                + 0.15 * np.mean(faces[start:end])
            )
            intonation_quality = float(
                0.72 * np.mean(intonation[start:end])
                + 0.28 * np.percentile(intonation[start:end], 20)
            )
            crescendo = float(
                np.clip(
                    np.mean(energy_s[end - thirds : end])
                    - np.mean(energy_s[start : start + thirds]),
                    -0.5, 0.5,
                )
                + 0.5
            )

            # Prefer an audible cadence/release over cutting through the middle
            # of a note. Look just inside and just after the proposed ending.
            before = float(np.mean(energy_s[max(start, end - boundary_radius) : end]))
            after_values = energy_s[end : min(n, end + boundary_radius)]
            after = float(np.mean(after_values)) if after_values.size else 0.0
            edge_energy = float(np.mean(energy_s[max(start, end - 2) : end]))
            edge_flux = float(np.mean(flux_s[max(start, end - 2) : min(n, end + 1)]))
            release = float(np.clip(0.5 + before - after, 0.0, 1.0))
            natural_end = 0.42 * (1.0 - edge_energy) + 0.36 * release + 0.22 * (1.0 - edge_flux)
            opening = 0.40 * (1.0 - float(energy_s[start])) + 0.60 * hook

            # A complete classical phrase can hold attention without constant
            # pop-style novelty. Reward sustained musical activity separately
            # from the opening accent and compare both ends before choosing a
            # window that the renderer may turn into a soft loop.
            retention_quality = (
                0.45 * activity
                + 0.25 * active_share
                + 0.18 * (1.0 - quiet_share)
                + 0.12 * novelty
            )
            loop_bins = max(1, min(window // 3, int(round(2.0 / interval))))
            loop_difference = (
                0.46 * abs(
                    float(np.mean(energy_s[start : start + loop_bins]))
                    - float(np.mean(energy_s[end - loop_bins : end]))
                )
                + 0.32 * abs(
                    float(np.mean(flux_s[start : start + loop_bins]))
                    - float(np.mean(flux_s[end - loop_bins : end]))
                )
                + 0.22 * abs(
                    float(np.mean(intonation[start : start + loop_bins]))
                    - float(np.mean(intonation[end - loop_bins : end]))
                )
            )
            boundary_match = float(np.clip(1.0 - loop_difference / 0.55, 0.0, 1.0))
            start_chroma = np.sum(chroma[start : start + loop_bins], axis=0)
            end_chroma = np.sum(chroma[end - loop_bins : end], axis=0)
            start_chroma /= float(np.linalg.norm(start_chroma)) + 1e-9
            end_chroma /= float(np.linalg.norm(end_chroma)) + 1e-9
            tonal_evidence = float(np.linalg.norm(start_chroma) * np.linalg.norm(end_chroma))
            if tonal_evidence > 0.05:
                harmony_match = float(np.clip(np.dot(start_chroma, end_chroma), 0.0, 1.0))
                start_pc = int(np.argmax(start_chroma))
                end_pc = int(np.argmax(end_chroma))
                pitch_distance = min((start_pc - end_pc) % 12, (end_pc - start_pc) % 12)
                same_note = float(math.exp(-((pitch_distance / 0.85) ** 2)))
                end_from_start = (end_pc - start_pc) % 12
                dominant_distance = min(
                    abs(end_from_start - 7),
                    12 - abs(end_from_start - 7),
                )
                leading_distance = min(
                    abs(end_from_start - 11),
                    12 - abs(end_from_start - 11),
                )
                dominant_resolution = max(
                    math.exp(-((dominant_distance / 1.15) ** 2)),
                    0.88 * math.exp(-((leading_distance / 0.85) ** 2)),
                )
            else:
                harmony_match = same_note = dominant_resolution = 0.0
            end_silence = float(np.clip(
                (0.22 - np.mean(energy_s[end - loop_bins : end])) / 0.22,
                0.0,
                1.0,
            ))
            start_attack = float(np.clip(
                0.58 * hook
                + 0.42 * np.mean(flux_s[start : start + loop_bins]),
                0.0,
                1.0,
            ))
            same_note_loop = 0.50 * same_note + 0.28 * harmony_match + 0.22 * boundary_match
            cadence_loop = (
                0.52 * dominant_resolution
                + 0.26 * start_attack
                + 0.22 * release
            )
            pause_loop = 0.56 * end_silence + 0.29 * start_attack + 0.15 * boundary_match
            loop_quality = float(np.clip(max(
                boundary_match,
                same_note_loop,
                cadence_loop,
                pause_loop,
            ), 0.0, 1.0))

            score = (
                0.10 * activity
                + 0.18 * first_second
                + 0.12 * hook
                + 0.20 * retention_quality
                + 0.07 * peak
                + 0.03 * novelty
                + 0.03 * visual
                + 0.01 * crescendo
                + 0.08 * natural_end
                + 0.06 * loop_quality
                + 0.02 * opening
                + 0.03 * duration_quality
                + 0.07 * intonation_quality
            )
            # Long quiet tails are especially expensive for short-form
            # retention, even when the peak itself is strong.
            if activity < 0.08:
                score *= 0.55
            elif quiet_share > 0.34:
                score *= max(0.68, 1.0 - 0.55 * (quiet_share - 0.34))
            if intonation_quality < 0.30:
                score *= 0.84
            if first_second < 0.34:
                score *= 0.68
            components = {
                "мощная первая секунда": first_second,
                "сильное начало": hook,
                "удерживающая динамика": retention_quality,
                "музыкальная кульминация": peak,
                "смена музыкальной фактуры": novelty,
                "выразительное движение": visual,
                "нарастание": crescendo,
                "естественное окончание": natural_end,
                "плавный повтор": loop_quality,
                "повтор на той же ноте или гармонии": same_note_loop,
                "доминантовое разрешение в начало": cadence_loop,
                "пауза перед повторным вступлением": pause_loop,
                "интонационная устойчивость": intonation_quality,
            }
            scored.append((score, start, window, components))
    if not scored:
        return []

    scored.sort(reverse=True, key=lambda item: item[0])
    selected: list[tuple[float, int, int, dict[str, float]]] = []
    minimum_gap = max(0, int(config.minimum_gap_seconds / interval))
    for item in scored:
        _, start, window, _ = item
        end = start + window
        if all(
            end + minimum_gap <= old_start
            or old_start + old_window + minimum_gap <= start
            for _, old_start, old_window, _ in selected
        ):
            selected.append(item)
        if len(selected) >= config.clips_per_video:
            break
    # If the source is short, permit light overlap to still return useful alternatives.
    if len(selected) < config.clips_per_video:
        for item in scored:
            if item in selected:
                continue
            _, start, window, _ = item
            end = start + window
            sufficiently_different = True
            for _, old_start, old_window, _ in selected:
                old_end = old_start + old_window
                overlap = max(0, min(end, old_end) - max(start, old_start))
                if overlap / max(1, min(window, old_window)) > 0.58:
                    sufficiently_different = False
                    break
            if sufficiently_different:
                selected.append(item)
            if len(selected) >= config.clips_per_video:
                break

    raw_scores = np.asarray([item[0] for item in selected])
    if raw_scores.size > 1 and raw_scores.max() > raw_scores.min():
        display_scores = 72.0 + 25.0 * (raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min())
    else:
        display_scores = np.full(raw_scores.size, 85.0)

    result: list[Candidate] = []
    for rank, ((_, start_index, window, components), display_score) in enumerate(
        zip(selected, display_scores), start=1
    ):
        start = start_index * interval
        end = min(timeline.duration, (start_index + window) * interval)
        reasons = [name for name, _ in sorted(components.items(), key=lambda pair: pair[1], reverse=True)[:2]]
        result.append(
            Candidate(
                rank=rank, start=round(start, 3), end=round(end, 3),
                score=round(float(display_score), 1), reasons=reasons,
                components={key: round(value, 3) for key, value in components.items()},
            )
        )
    result.sort(key=lambda item: item.score, reverse=True)
    for rank, item in enumerate(result, start=1):
        item.rank = rank
    return result
