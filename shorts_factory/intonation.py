"""Opt-in, note-local intonation editing for unaccompanied violin.

Detect pitch by the YIN normalized difference function (de Cheveigné and
Kawahara, JASA 2002), cross-check it against actual spectral partials, then
make a restrained edit only inside a stable note. Nothing here diagnoses a
note from a score or assumes equal temperament is the performer's intention.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Callable

import numpy as np

ANALYSIS_RATE = 12000
HOP_SECONDS = 0.008
FRAME_SECONDS = 0.038
ALGORITHM_VERSION = 2
MAX_EDIT_COUNT = 30
LOCAL_REFERENCE_SECONDS = 8.0
SOURCE_REFERENCE_SECONDS = 45.0
PROGRESS = Callable[[str], None]


@dataclass(frozen=True)
class IntonationSettings:
    mode: str = "passages"
    strength: str = "gentle"
    reference_hz: float | None = None

    def __post_init__(self) -> None:
        if self.mode not in {"passages", "short_notes"}:
            raise ValueError("Выберите быстрые пассажи или короткие ноты")
        if self.strength not in {"gentle", "moderate"}:
            raise ValueError("Выберите деликатную или умеренную коррекцию")
        if self.reference_hz is not None and not 415.0 <= self.reference_hz <= 466.0:
            raise ValueError("Укажите строй A4 от 415 до 466 Гц или выберите «Авто»")

    @property
    def max_cents(self) -> float:
        return 10.0 if self.strength == "gentle" else 16.0


@dataclass
class PitchTrack:
    time: np.ndarray
    cents: np.ndarray
    confidence: np.ndarray
    harmonic_share: np.ndarray
    polyphonic: np.ndarray
    audible: np.ndarray


@dataclass(frozen=True)
class StableNote:
    first: int
    last: int
    start: float
    end: float
    cents: float
    confidence: float

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class NoteEdit:
    start: float
    end: float
    midi: int
    before_cents: float
    target_cents: float
    shift_cents: float
    confidence: float
    reference: str


def _fold_cents(value: np.ndarray | float) -> np.ndarray | float:
    return (value + 50.0) % 100.0 - 50.0


def _downsample(signal: np.ndarray, rate: int) -> np.ndarray:
    """Windowed-sinc anti-alias filter before subsampling or interpolation."""
    if rate == ANALYSIS_RATE:
        return signal.astype(np.float64, copy=False)
    cutoff = min(0.46, 0.44 * ANALYSIS_RATE / rate)
    n = np.arange(-36, 37, dtype=np.float64)
    kernel = 2.0 * cutoff * np.sinc(2.0 * cutoff * n) * np.hanning(n.size)
    kernel /= kernel.sum()
    filtered = np.convolve(signal, kernel, mode="same")
    if rate % ANALYSIS_RATE == 0:
        return filtered[::rate // ANALYSIS_RATE]
    return np.interp(np.arange(int(signal.size * ANALYSIS_RATE / rate)) * rate / ANALYSIS_RATE,
                     np.arange(signal.size), filtered)


def _yin_curve(frames: np.ndarray, min_period: int, max_period: int) -> np.ndarray:
    """YIN cumulative mean normalized difference, on equal support for each lag."""
    window = frames.shape[1] - max_period
    anchors = frames[:, :window]
    nfft = 1 << (frames.shape[1] + window - 1).bit_length()
    correlation = np.fft.irfft(
        np.fft.rfft(frames, nfft, axis=-1) * np.conj(np.fft.rfft(anchors, nfft, axis=-1)),
        nfft, axis=-1,
    )[:, :max_period + 1]
    power = np.pad(np.cumsum(frames * frames, axis=-1), ((0, 0), (1, 0)))
    lags = np.arange(max_period + 1)
    difference = np.maximum(0.0, power[:, window, None] + power[:, window + lags]
                            - power[:, lags] - 2 * correlation)
    cumulative = np.cumsum(difference[:, 1:], axis=-1)
    normalized = np.ones_like(difference)
    np.divide(difference[:, 1:] * lags[1:], cumulative, out=normalized[:, 1:], where=cumulative > 1e-12)
    normalized[:, :min_period] = 1.0
    return normalized


def _quadratic_offset(left: np.ndarray, middle: np.ndarray, right: np.ndarray) -> np.ndarray:
    denominator = left - 2.0 * middle + right
    offset = np.divide(0.5 * (left - right), denominator,
                       out=np.zeros_like(middle), where=np.abs(denominator) > 1e-12)
    return np.clip(offset, -0.5, 0.5)


def _crosscheck_peaks(f0: float, hz: np.ndarray, power: np.ndarray) -> tuple[float, float, bool]:
    """A second pitch or bass line must not be 'corrected' with the violin."""
    orders = np.rint(hz / f0)
    tolerance = np.maximum(11.0, hz * 0.016)
    matched = (orders >= 1.0) & (np.abs(hz - f0 * orders) <= tolerance)
    total = float(power.sum()) + 1e-12
    share = float(power[matched].sum() / total)
    bass_share = float(power[hz < f0 * 0.80].sum() / total)
    rival_share = float(np.max(power[~matched], initial=0.0) / total)
    polyphonic = bass_share > 0.085 or rival_share > 0.11 or share < 0.79
    if not np.any(matched):
        return f0, share, True
    # Longer partial periods interpolate more accurately than a one-bin FFT
    # peak, but use both measurements; disagreement means we abstain.
    useful = matched & (orders <= 9) & (power >= np.max(power) * 0.024)
    if not np.any(useful):
        return f0, share, True
    partial_f0 = hz[useful] / orders[useful]
    weights = np.sqrt(power[useful])
    spectral = float(np.dot(partial_f0, weights) / weights.sum())
    delta = abs(1200.0 * math.log2(spectral / f0))
    if delta > 18.0:
        return f0, share * 0.70, True
    return 0.65 * spectral + 0.35 * f0, share, polyphonic


def track_violin(samples: np.ndarray, rate: int) -> PitchTrack:
    """Analyse at ~8 ms hops; leave missing and mixed frames explicitly unvoiced."""
    mono = _downsample(np.mean(np.asarray(samples, dtype=np.float64), axis=1), rate)
    frame = round(FRAME_SECONDS * ANALYSIS_RATE)
    hop = round(HOP_SECONDS * ANALYSIS_RATE)
    if mono.size < frame:
        blank = np.empty(0)
        return PitchTrack(blank, blank, blank, blank, blank.astype(bool), blank.astype(bool))
    starts = np.arange(0, mono.size - frame + 1, hop)
    time = (starts + frame / 2.0) / ANALYSIS_RATE
    positions = np.arange(frame)
    power_rms = np.asarray([np.sqrt(np.mean(mono[i:i + frame] ** 2)) for i in starts])
    audible = power_rms >= max(0.00065, 0.024 * float(np.percentile(power_rms, 90)))
    cents = np.full(starts.size, np.nan)
    confidence = np.zeros(starts.size)
    harmonic_share = np.zeros(starts.size)
    polyphonic = np.zeros(starts.size, dtype=bool)
    min_period = 4
    max_period = math.ceil(ANALYSIS_RATE / 185.0) + 1
    fft_size = 4096
    window = np.hanning(frame)
    bins = np.arange(1, fft_size // 2)
    in_band = (bins * ANALYSIS_RATE / fft_size >= 65.0) & (bins * ANALYSIS_RATE / fft_size <= 5400.0)
    selected = np.flatnonzero(audible)
    for first in range(0, len(selected), 192):
        indexes = selected[first:first + 192]
        frames = mono[starts[indexes, None] + positions]
        frames = frames - frames.mean(axis=1, keepdims=True)
        periods = _yin_curve(frames, min_period, max_period)
        spectra = np.abs(np.fft.rfft(frames * window, fft_size, axis=-1))
        for row, index in enumerate(indexes):
            curve = periods[row]
            troughs = np.flatnonzero((curve[1:-1] <= curve[:-2]) & (curve[1:-1] < curve[2:])) + 1
            candidates = troughs[(troughs >= min_period) & (curve[troughs] < 0.26)]
            spectrum = spectra[row]
            peaks = bins[in_band & (spectrum[1:-1] > spectrum[:-2]) & (spectrum[1:-1] >= spectrum[2:])]
            if peaks.size == 0 or candidates.size == 0:
                polyphonic[index] = peaks.size >= 2
                continue
            peaks = peaks[spectrum[peaks] >= 0.045 * np.max(spectrum[peaks])]
            peaks = peaks[np.argsort(spectrum[peaks])[-24:]]
            log_magnitude = np.log(np.maximum(1e-12, spectrum))
            offsets = _quadratic_offset(log_magnitude[peaks - 1], log_magnitude[peaks], log_magnitude[peaks + 1])
            peak_hz = (peaks + offsets) * ANALYSIS_RATE / fft_size
            peak_power = spectrum[peaks] ** 2
            # Prefer the shortest good period (avoid returning half-frequency
            # just because two identical cycles correlate slightly better).
            best = None
            for lag in candidates[:4]:
                offset = float(_quadratic_offset(curve[lag - 1], curve[lag], curve[lag + 1]))
                fundamental = ANALYSIS_RATE / (lag + offset)
                if not 185.0 <= fundamental <= 2800.0:
                    continue
                hz, share, mixed = _crosscheck_peaks(fundamental, peak_hz, peak_power)
                q = (1.0 - curve[lag]) * share
                if best is None or q > best[0] + 0.09:
                    best = (q, hz, share, mixed)
                if q >= 0.87 and not mixed:
                    best = (q, hz, share, mixed)
                    break
            if best:
                q, hz, share, mixed = best
                confidence[index], harmonic_share[index], polyphonic[index] = q, share, mixed
                if q >= 0.73 and share >= 0.86 and not mixed:
                    cents[index] = 6900.0 + 1200.0 * math.log2(hz / 440.0)
            else:
                polyphonic[index] = peaks.size >= 2
    return PitchTrack(time, cents, confidence, harmonic_share, polyphonic, audible)


def _stable_notes(track: PitchTrack) -> list[StableNote]:
    """Find pitch islands first; don't chop glissandi into chromatic notes."""
    good = np.flatnonzero(np.isfinite(track.cents))
    runs: list[list[int]] = []
    current: list[int] = []
    for i in good:
        if current and (i - current[-1] > 3 or abs(track.cents[i] - np.median(track.cents[current[-5:]])) > 40.0):
            runs.append(current)
            current = []
        current.append(int(i))
    if current:
        runs.append(current)
    notes: list[StableNote] = []
    for run in runs:
        start, end = track.time[run[0]] - HOP_SECONDS / 2, track.time[run[-1]] + HOP_SECONDS / 2
        if end - start < 0.112 or len(run) / (run[-1] - run[0] + 1) < 0.90:
            continue
        values = track.cents[run]
        middle = values[2:-2]
        low, median, high = np.percentile(middle, [10, 50, 90])
        drift = abs(float(np.median(middle[:4])) - float(np.median(middle[-4:])))
        # A moving pitch centre is ambiguous: portamento, finger placement
        # settling, and meaningful vibrato aren't pitch errors.
        if high - low > 18.0 or drift > 12.0 or np.any(track.polyphonic[run[0] + 2:run[-1] - 1]):
            continue
        confidence = float(np.percentile(track.confidence[run], 25))
        if confidence < 0.80:
            continue
        notes.append(StableNote(run[0], run[-1], float(start), float(end), float(median), confidence))
    return notes


def _recording_tuning(notes: list[StableNote]) -> float | None:
    """Estimate a common offset robustly, without letting one pitch dominate."""
    if len(notes) < 5:
        return None
    values = np.asarray([note.cents for note in notes])
    nominal = np.rint(values / 100.0).astype(int) % 12
    # Cap the contribution of repeated notes (e.g. a single open A string).
    weights = np.asarray([note.confidence for note in notes]) / np.sqrt(np.bincount(nominal, minlength=12)[nominal])
    grid = np.arange(-50.0, 50.0, 1.0)
    residuals = _fold_cents(values)
    distances = _fold_cents(residuals[:, None] - grid)
    evidence = (weights[:, None] * np.exp(-0.5 * (distances / 7.0) ** 2)).sum(axis=0)
    peak = int(np.argmax(evidence))
    matched = np.abs(distances[:, peak]) <= 12.0
    if (
        np.count_nonzero(matched) < 5
        or len(set(nominal[matched])) < 3
        or float(weights[matched].sum() / weights.sum()) < 0.46
        or evidence[peak] < 1.32 * float(np.max(evidence[np.abs(_fold_cents(grid - grid[peak])) > 17.0]))
    ):
        return None
    estimated = float(_fold_cents(grid[peak] + np.median(distances[matched, peak])))
    return estimated if abs(estimated) <= 38.0 else None


def _is_fast_run(notes: list[StableNote], index: int, track: PitchTrack) -> bool:
    note = notes[index]
    neighbour_indices = range(max(0, index - 3), min(len(notes), index + 4))
    nearby = [notes[i] for i in neighbour_indices if i != index
              and notes[i].duration <= 0.39 and abs(notes[i].start - note.start) <= 0.49
              and abs(notes[i].cents - note.cents) >= 65.0]
    if len(nearby) >= 2 and any(
        max(0.0, other.start - note.end, note.start - other.end) <= 0.095 for other in nearby
    ):
        return True
    # Neighbours can be too short to edit but still supply reliable rhythmic
    # context. Require two distinct nearby pitched articulations (not noise/flux).
    local = np.flatnonzero(
        (track.time >= note.start - 0.34) & (track.time <= note.end + 0.34)
        & ((track.time < note.start) | (track.time > note.end))
        & (np.abs(track.cents - note.cents) >= 65.0)
    )
    if len(local) < 8:
        return False
    jumps = (np.diff(local) > 2) | (np.abs(np.diff(track.cents[local])) > 42.0)
    groups = np.split(local, np.flatnonzero(jumps) + 1)
    nearby_runs = [
        item for item in groups if len(item) >= 4 and item[-1] - item[0] <= 31
        and float(np.ptp(track.cents[item])) <= 32.0
        and max(0.0, track.time[item[0]] - note.end, note.start - track.time[item[-1]]) < 0.26
    ]
    return len(nearby_runs) >= 2 and any(
        max(0.0, track.time[item[0]] - note.end, note.start - track.time[item[-1]]) <= 0.105
        for item in nearby_runs
    )


def _context_reference(notes: list[StableNote], index: int, grid_pitch: float) -> tuple[float | None, str]:
    note = notes[index]
    other_pitches = [
        other.cents for k, other in enumerate(notes)
        if k != index and abs(other.start - note.start) <= 8.0
        and abs(other.cents - grid_pitch) < 38.0
    ]
    if len(other_pitches) >= 2:
        values = np.asarray(other_pitches)
        middle = float(np.median(values))
        near = np.abs(values - middle) <= 7.5
        if np.count_nonzero(near) >= 2 and float(np.mean(near)) >= 0.60 and abs(middle - grid_pitch) <= 27.0:
            return float(np.median(values[near])), "context"
        # Repeated pitches that don't agree may be intentionally context
        # dependent. Don't substitute a tempered guess for lost evidence.
        return None, "ambiguous"
    return grid_pitch, "tuning"


def _repeat_reference(note: StableNote, references: list[StableNote]) -> float | None:
    """Use independent repetitions of this pitch, not a guessed A4 or a grid."""
    matches = sorted((other for other in references
        if other.confidence >= 0.85 and abs(other.cents - note.cents) <= 36.0
        and abs(other.start - note.start) <= SOURCE_REFERENCE_SECONDS
        and max(other.start - note.end, note.start - other.end) >= 0.18
    ), key=lambda other: other.start)
    groups: list[list[StableNote]] = []
    for other in matches:
        # Gaps in the detector during a single bow stroke are not repetitions.
        if groups and other.start - groups[-1][-1].end < 0.18:
            groups[-1].append(other)
        else:
            groups.append([other])
    if len(groups) < 2 or not any(abs(other.start - note.start) <= LOCAL_REFERENCE_SECONDS for other in matches):
        return None
    pitches = [other.cents for other in matches]
    if max(pitches) - min(pitches) > 9.0 or min(abs(pitch - note.cents) for pitch in pitches) < 10.5:
        return None
    return float(np.median([np.median([other.cents for other in group]) for group in groups]))


def plan_corrections(
    track: PitchTrack, settings: IntonationSettings, *, reference_notes: list[StableNote] | None = None,
) -> tuple[list[NoteEdit], dict]:
    """Turn stable note evidence into small, auditable, bounded correction requests."""
    notes = _stable_notes(track)
    audible_count = int(np.count_nonzero(track.audible))
    poly_share = float(np.count_nonzero(track.polyphonic & track.audible) / max(1, audible_count))
    report: dict = {
        "status": "no_edits", "reason": "no_candidates", "settings": asdict(settings),
        "algorithm": ALGORITHM_VERSION, "stable_notes": len(notes), "reference_hz": None,
        "mixed_share": round(poly_share, 3), "eligible_notes": 0,
        "planned_count": 0, "applied_count": 0, "edits": [],
    }
    if audible_count < 20:
        report["reason"] = "quiet"
        return [], report
    # An unaccompanied recording may contain double stops and reverberant
    # note-to-note transitions. Only a clean, sustained local island is editable;
    # a mixed/unclear recording with no such islands is rejected outright.
    clean_share = float(np.count_nonzero(np.isfinite(track.cents)) / max(1, audible_count))
    if poly_share > 0.26 and (clean_share < 0.14 or len(notes) < 2):
        report["reason"] = "mixed"
        return [], report
    offset = (1200.0 * math.log2(settings.reference_hz / 440.0)
              if settings.reference_hz is not None else _recording_tuning(notes))
    if offset is None:
        report["reason"] = "uncertain_tuning"
        references = notes + (reference_notes or [])
    else:
        report["reference_hz"] = round(440.0 * (2.0 ** (offset / 1200.0)), 1)
    cap = settings.max_cents - 0.2  # Headroom for the independent pitch recheck.
    strength = 0.54 if settings.strength == "gentle" else 0.70
    proposals = []
    for index, note in enumerate(notes):
        if note.duration > (0.34 if settings.mode == "passages" else 0.45):
            continue
        if settings.mode == "passages" and not _is_fast_run(notes, index, track):
            continue
        report["eligible_notes"] += 1
        if offset is None:
            target, reference = _repeat_reference(note, references), "context"
            midi = round(note.cents / 100.0)  # Label only; never used to set the pitch.
        else:
            midi = round((note.cents - offset) / 100.0)
            grid = 100.0 * midi + offset
            if abs(grid - note.cents) >= 39.0:  # Don't guess the meant semitone.
                continue
            target, reference = _context_reference(notes, index, grid)
        if target is None:
            continue
        delta = target - note.cents
        minimum = 10.5 if reference == "context" else 13.0
        if not minimum <= abs(delta) <= 37.0:
            continue
        # Correct part of the offset, with a comfort zone around the target.
        # When the only anchor is repeated notes, be more conservative than
        # with a known reference: the difference might still be expressive.
        change = math.copysign(min(6.0 if offset is None else cap, strength * (abs(delta) - 3.0)), delta)
        left, right = note.start + 0.021, note.end - 0.021
        if right - left < 0.065:
            continue
        proposals.append(NoteEdit(left, right, midi, note.cents, target, change, note.confidence, reference))
    quota = min(MAX_EDIT_COUNT, max(2, math.ceil(0.30 * report["eligible_notes"])))
    chosen = sorted(proposals, key=lambda item: item.confidence * abs(item.shift_cents), reverse=True)[:quota]
    report["planned_count"] = len(chosen)
    return sorted(chosen, key=lambda item: item.start), report


def _cubic_resample(samples: np.ndarray, at: np.ndarray) -> np.ndarray:
    integer = np.floor(at).astype(int)
    x = (at - integer)[:, None]
    a, b, c, d = (samples[np.clip(integer + offset, 0, len(samples) - 1)] for offset in (-1, 0, 1, 2))
    return b + 0.5 * x * (c - a + x * (2*a - 5*b + 4*c - d + x * (3*(b - c) + d - a)))


def _rms(value: np.ndarray) -> float:
    return math.sqrt(float(np.mean(np.square(value))) + 1e-15)


def _central_pitch(samples: np.ndarray, rate: int) -> float | None:
    track = track_violin(samples, rate)
    valid = np.isfinite(track.cents)
    return float(np.median(track.cents[valid])) if np.count_nonzero(valid) >= 2 else None


def _render_note(
    original: np.ndarray, rate: int, edit: NoteEdit,
) -> tuple[int, int, np.ndarray, float, float] | None:
    """Fixed-length, phase-aligned micro-resampling; reject weak seams.

    For tiny offsets, a windowed sub-millisecond time warp is more local than
    processing the whole mix. Both stereo channels use identical sample
    positions. Raised-cosine seams are cycle-aligned against the dry signal.
    """
    left, right = round(edit.start * rate), round(edit.end * rate)
    if left < 0 or right > len(original) or right - left < round(0.065 * rate):
        return None
    dry = original[left:right]
    if _rms(dry) < 0.00065:
        return None
    t = np.arange(left, right, dtype=np.float64)
    ramp = min(round(0.012 * rate), t.size // 6)
    fade = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, ramp))
    blend = np.ones(t.size)
    blend[:ramp], blend[-ramp:] = fade, fade[::-1]
    seam_i = np.r_[np.arange(ramp), np.arange(t.size - ramp, t.size)]
    seam = dry[seam_i].astype(np.float64)
    seam_weight = (blend[seam_i] * (1.0 - blend[seam_i]))[:, None]
    dry_center = _central_pitch(dry[ramp:-ramp], rate)
    if dry_center is None or abs(dry_center - edit.before_cents) > 9.0:
        return None
    period = rate / (440.0 * 2.0 ** ((dry_center - 6900.0) / 1200.0))
    inner = dry[ramp:-ramp]
    step = max(1, round(0.008 * rate))
    bins = len(inner) // step
    levels = np.sqrt(np.mean(np.square(inner[:bins * step].reshape(bins, step, -1)), axis=(1, 2)))
    if np.any(np.abs(np.diff(20.0 * np.log10(np.maximum(levels, 1e-5)))) > 6.5):
        return None  # A separate bow attack inside a same-pitch island.
    for fraction in (1.0, 0.67, 0.48):
        cents = edit.shift_cents * fraction
        ratio = 2.0 ** (cents / 1200.0)
        warp = t + (ratio - 1.0) * (t - t.mean())
        # Find the sub-cycle alignment with the lowest crossfade energy loss
        # on both edges, not just the best correlation at one join.
        best = None
        for offset in np.linspace(-0.49 * period, 0.49 * period, 17):
            estimate = _cubic_resample(original, warp[seam_i] + offset)
            error = (seam - estimate) ** 2 * seam_weight
            relative = error.reshape(2, ramp, -1).sum(axis=(1, 2)) / (
                (seam ** 2 * seam_weight).reshape(2, ramp, -1).sum(axis=(1, 2)) + 1e-12
            )
            cost = max(relative) + 0.22 * float(np.mean(relative)) + 0.03 * abs(offset) / period
            if best is None or cost < best[0]:
                best = (float(cost), float(offset))
        if best is None or best[0] > 1.30 or np.max(np.abs(warp - t + best[1])) > 0.004 * rate:
            continue
        wet = _cubic_resample(original, warp + best[1])
        # Do not produce a louder or quieter rendition in A/B mode.
        gain = _rms(dry[ramp:-ramp]) / max(1e-8, _rms(wet[ramp:-ramp]))
        if not 0.84 <= gain <= 1.19:
            continue
        mixed = dry + blend[:, None] * (wet * gain - dry)
        seam_levels = [
            _rms(mixed[a:b]) / _rms(dry[a:b])
            for a, b in ((0, ramp), (len(dry) - ramp, len(dry)))
        ]
        if not all(0.83 <= level <= 1.14 for level in seam_levels):
            continue
        if np.max(np.abs(mixed)) > max(0.985, float(np.max(np.abs(dry)))) + 1e-6:
            continue
        actual = _central_pitch(mixed[ramp:-ramp], rate)
        if actual is None:
            continue
        measured = actual - dry_center
        if not 0.55 <= measured / cents <= 1.45 or abs(measured) > abs(edit.shift_cents) + 0.2:
            continue
        if abs(actual - edit.target_cents) >= abs(dry_center - edit.target_cents) - 1.2:
            continue
        return left, right, mixed.astype(original.dtype), dry_center, measured
    return None


def correct_intonation(
    samples: np.ndarray, rate: int, settings: IntonationSettings,
    progress: PROGRESS | None = None, *, load_reference_notes: Callable[[], list[StableNote]] | None = None,
) -> tuple[np.ndarray, dict]:
    """Apply qualified edits and verify pitch, seamlessness, level and timing."""
    original = np.asarray(samples, dtype=np.float32)
    if original.ndim != 2 or not 1 <= original.shape[1] <= 2 or rate < ANALYSIS_RATE:
        raise ValueError("Для коррекции нужна моно- или стереодорожка с частотой ≥12 кГц")
    if not np.all(np.isfinite(original)):
        raise ValueError("Аудиодорожка содержит повреждённые отсчёты")
    if progress:
        progress("Интонация: проверяю основной тон, обертоны и строй записи…")
    track = track_violin(original, rate)
    edits, report = plan_corrections(track, settings)
    if not edits and report["reason"] == "uncertain_tuning" and report["eligible_notes"] and load_reference_notes:
        references = load_reference_notes()
        if references:
            edits, report = plan_corrections(track, settings, reference_notes=references)
    if not edits:
        return original, report
    if progress:
        progress(f"Интонация: {len(edits)} нот на проверку; атаки и окончания не трогаю…")
    result = original.copy()
    log = []
    for edit in edits:
        rendered = _render_note(original, rate, edit)
        if rendered is None:
            continue
        left, right, replacement, before, actual = rendered
        result[left:right] = replacement
        log.append({
            "start": round(left / rate, 3), "end": round(right / rate, 3), "midi": edit.midi,
            "before_cents": round(before - edit.target_cents, 1),
            "shift_cents": round(actual, 1), "after_cents": round(before + actual - edit.target_cents, 1),
            "reference": edit.reference,
        })
    report.update({
        "status": "ready" if log else "no_edits",
        "reason": "" if log else "failed_quality_check",
        "applied_count": len(log), "edits": log,
    })
    return (result if log else original), report
