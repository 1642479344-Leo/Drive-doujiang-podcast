"""《赛博豆浆油条》内置零版权播客声音设计模块：
- 片头/片尾：1 号「清爽轻电子电钢琴（早咖啡风，106 BPM）」
- 板块转场：清脆马林巴 + 电钢转场音（1.85s）
- 正片铺底：4 号「温暖氛围垫音 + 轻爵士刷鼓（88 BPM 无缝 4 小节循环）」
"""

from __future__ import annotations

import math
import random
import struct
from typing import List, Tuple

SAMPLE_RATE = 44100
TWO_PI = 2.0 * math.pi


def _midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def _add_mono(
    bl: List[float],
    br: List[float],
    start_sec: float,
    samples: List[float],
    gain: float = 1.0,
    pan: float = 0.0,
) -> None:
    start = int(start_sec * SAMPLE_RATE)
    n_master = len(bl)
    gl = gain * math.sqrt(max(0.0, 0.5 * (1.0 - pan)))
    gr = gain * math.sqrt(max(0.0, 0.5 * (1.0 + pan)))
    for i, s in enumerate(samples):
        idx = start + i
        if 0 <= idx < n_master:
            bl[idx] += s * gl
            br[idx] += s * gr


def _synth_rhodes_note(freq: float, dur: float, vel: float = 0.7) -> List[float]:
    n = int(dur * SAMPLE_RATE)
    out = [0.0] * n
    att = int(0.008 * SAMPLE_RATE)
    rel = int(0.04 * SAMPLE_RATE)
    for i in range(n):
        t = i / SAMPLE_RATE
        env = math.exp(-t * 1.6)
        if i < att:
            env *= i / att
        if i > n - rel:
            env *= max(0.0, (n - i) / rel)
        mod = math.sin(TWO_PI * freq * 7.0 * t) * math.exp(-t * 14.0) * 0.35 * vel
        body = (
            math.sin(TWO_PI * freq * t + mod)
            + 0.22 * math.sin(TWO_PI * freq * 2.0 * t) * math.exp(-t * 3.5)
            + 0.06 * math.sin(TWO_PI * freq * 3.0 * t) * math.exp(-t * 6.0)
        )
        out[i] = body * env * vel * (1.0 + 0.06 * math.sin(TWO_PI * 4.2 * t)) * 0.45
    return out


def _synth_bass_note(freq: float, dur: float, vel: float = 0.7) -> List[float]:
    n = int(dur * SAMPLE_RATE)
    out = [0.0] * n
    for i in range(n):
        t = i / SAMPLE_RATE
        env = math.exp(-t * 2.2) * min(1.0, i / (0.012 * SAMPLE_RATE))
        out[i] = (
            math.sin(TWO_PI * freq * t)
            + 0.30 * math.sin(TWO_PI * freq * 2.0 * t) * math.exp(-t * 4.0)
        ) * env * vel * 0.45
    return out


def _synth_soft_kick(vel: float = 0.65) -> List[float]:
    n = int(0.24 * SAMPLE_RATE)
    out = [0.0] * n
    ph = 0.0
    for i in range(n):
        t = i / SAMPLE_RATE
        ph += TWO_PI * (46.0 + 95.0 * math.exp(-t * 32.0)) / SAMPLE_RATE
        out[i] = (math.sin(ph) * math.exp(-t * 14.0) + math.exp(-t * 180.0) * 0.22) * vel * 0.70
    return out


def _synth_rimshot(vel: float = 0.45) -> List[float]:
    n = int(0.09 * SAMPLE_RATE)
    rng = random.Random(42)
    out = [0.0] * n
    for i in range(n):
        t = i / SAMPLE_RATE
        tone = (
            math.sin(TWO_PI * 780.0 * t) * 0.5
            + math.sin(TWO_PI * 1420.0 * t) * 0.35
        ) * math.exp(-t * 55.0)
        out[i] = (tone + rng.uniform(-1.0, 1.0) * math.exp(-t * 70.0) * 0.32) * vel * 0.55
    return out


def _synth_shaker(vel: float = 0.22, dur: float = 0.055) -> List[float]:
    n = int(dur * SAMPLE_RATE)
    rng = random.Random(int(vel * 10000) + n)
    out = [0.0] * n
    prev = 0.0
    for i in range(n):
        t = i / SAMPLE_RATE
        raw = rng.uniform(-1.0, 1.0)
        hp = raw - 0.85 * prev
        prev = raw
        env = (
            math.sin(math.pi * min(1.0, t / 0.008))
            if t < 0.004
            else math.exp(-(t - 0.004) * 58.0)
        )
        out[i] = hp * env * vel * 0.32
    return out


def _synth_marimba_chime(freq: float, dur: float = 0.72, vel: float = 0.65) -> List[float]:
    n = int(dur * SAMPLE_RATE)
    out = [0.0] * n
    for i in range(n):
        t = i / SAMPLE_RATE
        env = math.exp(-t * 7.8)
        out[i] = (
            math.sin(TWO_PI * freq * t)
            + 0.28 * math.sin(TWO_PI * freq * 4.0 * t) * math.exp(-t * 22.0)
        ) * env * vel * 0.55
    return out


def _synth_warm_pad(freq: float, dur: float, vel: float = 0.42) -> List[float]:
    n = int(dur * SAMPLE_RATE)
    out = [0.0] * n
    att = int(0.45 * SAMPLE_RATE)
    rel = int(0.65 * SAMPLE_RATE)
    for i in range(n):
        t = i / SAMPLE_RATE
        env = 1.0
        if i < att:
            env = 0.5 * (1.0 - math.cos(math.pi * i / att))
        elif i > n - rel:
            env = 0.5 * (1.0 - math.cos(math.pi * max(0, n - i) / rel))
        s = (
            0.55 * math.sin(TWO_PI * freq * t)
            + 0.30 * math.sin(TWO_PI * (freq * 1.003) * t)
            + 0.15 * math.sin(TWO_PI * (freq * 2.0) * t)
        )
        out[i] = s * env * vel * 0.35
    return out


def render_intro_outro_bgm(duration_sec: float) -> Tuple[List[float], List[float]]:
    """生成 1 号「清爽轻电子电钢琴（早咖啡风，106 BPM）」双声道音轨。"""
    bpm = 106.0
    beat = 60.0 / bpm
    n = max(1, int(duration_sec * SAMPLE_RATE))
    bl, br = [0.0] * n, [0.0] * n
    chords = [
        (53, [65, 69, 72, 76]),
        (52, [64, 67, 71, 74]),
        (50, [62, 65, 69, 72]),
        (55, [65, 69, 71, 76]),
    ]
    bar_len = 4 * beat
    for bar in range(int(math.ceil(duration_sec / bar_len))):
        bt = bar * bar_len
        bm, notes = chords[bar % 4]
        for k, m in enumerate(notes):
            _add_mono(bl, br, bt + k * 0.018, _synth_rhodes_note(_midi_to_hz(m), 3.6 * beat, 0.52), pan=-0.2 + 0.13 * k)
        _add_mono(bl, br, bt + 2.5 * beat, _synth_rhodes_note(_midi_to_hz(notes[-1] + 12), 1.4 * beat, 0.30), pan=0.3)
        _add_mono(bl, br, bt, _synth_bass_note(_midi_to_hz(bm - 12), 1.8 * beat, 0.65))
        _add_mono(bl, br, bt + 2.5 * beat, _synth_bass_note(_midi_to_hz(bm - 12), 1.3 * beat, 0.50))
        _add_mono(bl, br, bt, _synth_soft_kick(0.62))
        _add_mono(bl, br, bt + 1.0 * beat, _synth_rimshot(0.40), pan=0.15)
        _add_mono(bl, br, bt + 2.5 * beat, _synth_soft_kick(0.50))
        _add_mono(bl, br, bt + 3.0 * beat, _synth_rimshot(0.42), pan=-0.15)
        for e in range(8):
            _add_mono(bl, br, bt + e * 0.5 * beat, _synth_shaker(0.20 if e % 2 == 0 else 0.12), pan=0.25 if e % 2 == 0 else -0.25)

    peak = max(max(abs(x) for x in bl), max(abs(x) for x in br), 1e-6)
    scale = 0.75 / peak
    return [x * scale for x in bl], [x * scale for x in br]


def render_transition_stinger() -> Tuple[List[float], List[float]]:
    """生成 1.85 秒清脆马林巴 + 电钢板块转场音效。"""
    n = int(1.85 * SAMPLE_RATE)
    bl, br = [0.0] * n, [0.0] * n
    for idx, m in enumerate([72, 76, 79, 84]):
        _add_mono(bl, br, 0.08 + idx * 0.10, _synth_marimba_chime(_midi_to_hz(m), 0.75, 0.68), pan=-0.3 + idx * 0.2)
    _add_mono(bl, br, 0.38, _synth_rhodes_note(_midi_to_hz(60), 1.35, 0.42))
    _add_mono(bl, br, 0.38, _synth_rhodes_note(_midi_to_hz(64), 1.35, 0.36), pan=0.15)
    d = int(0.18 * SAMPLE_RATE)
    for i in range(d, n):
        bl[i] += br[i - d] * 0.16
        br[i] += bl[i - d] * 0.14
    peak = max(max(abs(x) for x in bl), max(abs(x) for x in br), 1e-6)
    scale = 0.48 / peak
    return [x * scale for x in bl], [x * scale for x in br]


def render_body_bed_loop() -> Tuple[List[float], List[float]]:
    """生成 4 号「温暖氛围垫音 + 轻爵士刷鼓（88 BPM）」无缝 4 小节循环（约 10.9 秒）。"""
    bpm = 88.0
    beat = 60.0 / bpm
    bar_len = 4 * beat
    n = int(round(4 * bar_len * SAMPLE_RATE))
    bl, br = [0.0] * n, [0.0] * n
    chords = [
        [60, 64, 67, 71],
        [57, 60, 64, 67],
        [62, 65, 69, 72],
        [59, 62, 67, 71],
    ]
    for bar in range(4):
        bt = bar * bar_len
        for k, m in enumerate(chords[bar]):
            _add_mono(bl, br, bt, _synth_warm_pad(_midi_to_hz(m), bar_len + 0.35, 0.42), pan=-0.35 + k * 0.23)
        for e in range(8):
            swing = 0.05 * beat if e % 2 == 1 else 0.0
            _add_mono(bl, br, bt + e * 0.5 * beat + swing, _synth_shaker(0.20 if e % 2 == 0 else 0.12, dur=0.08), pan=0.2 if e % 2 == 0 else -0.2)
    peak = max(max(abs(x) for x in bl), max(abs(x) for x in br), 1e-6)
    scale = 0.72 / peak
    return [x * scale for x in bl], [x * scale for x in br]


def stereo_floats_to_pcm16(bl: List[float], br: List[float]) -> bytes:
    """将归一化双声道浮点样本打包为 16-bit 交错 PCM 字节流。"""
    n = min(len(bl), len(br))
    pcm = bytearray(n * 4)
    for i in range(n):
        il = int(max(-32767, min(32767, bl[i] * 32767)))
        ir = int(max(-32767, min(32767, br[i] * 32767)))
        struct.pack_into("<hh", pcm, i * 4, il, ir)
    return bytes(pcm)
