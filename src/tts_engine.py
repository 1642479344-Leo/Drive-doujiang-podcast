"""双人语音合成（Edge-TTS / 可选 Gemini TTS）与《声动早咖啡》风格多轨混音引擎。"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.sound_design import (
    SAMPLE_RATE,
    render_body_bed_loop,
    render_intro_outro_bgm,
    render_transition_stinger,
    stereo_floats_to_pcm16,
)
from src.writer import DialogueLine

logger = logging.getLogger(__name__)


def split_long_text(text: str, max_chars: int = 320) -> List[str]:
    """按中文句末标点拆分超长段落，提升 TTS 合成稳定性与自然停顿。"""
    cleaned = (text or "").strip()
    if len(cleaned) <= max_chars:
        return [cleaned] if cleaned else []

    sentences = re.split(r"(?<=[。！？；!?])", cleaned)
    chunks: List[str] = []
    current = ""
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(current) + len(sent) <= max_chars:
            current += sent
        else:
            if current:
                chunks.append(current)
            if len(sent) > max_chars:
                for idx in range(0, len(sent), max_chars):
                    chunks.append(sent[idx : idx + max_chars])
                current = ""
            else:
                current = sent
    if current:
        chunks.append(current)
    return chunks


def _gain_to_db(gain: float) -> float:
    return 20.0 * math.log10(max(gain, 1e-5))


async def _synthesize_edge_chunk(
    text: str,
    voice: str,
    rate: str,
    pitch: str,
    output_path: Path,
    semaphore: asyncio.Semaphore,
    max_retries: int = 4,
) -> None:
    """调用 edge-tts 合成单个音频片段，内置并发控制与指数退避重试。"""
    import edge_tts  # type: ignore

    async with semaphore:
        last_err: Exception = RuntimeError("未知 TTS 错误")
        for attempt in range(1, max_retries + 1):
            try:
                communicate = edge_tts.Communicate(
                    text=text, voice=voice, rate=rate, pitch=pitch
                )
                await communicate.save(str(output_path))
                if output_path.exists() and output_path.stat().st_size > 0:
                    return
                raise RuntimeError("Edge-TTS 生成了空音频文件")
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                wait_sec = min(2**attempt, 12)
                logger.warning(
                    "Edge-TTS 合成失败 (第 %d/%d 次，%ds 后重试): %s",
                    attempt,
                    max_retries,
                    wait_sec,
                    exc,
                )
                await asyncio.sleep(wait_sec)
        raise RuntimeError(f"Edge-TTS 多次重试仍失败: {last_err}") from last_err


async def _synthesize_all_edge_chunks(
    plan: List[Tuple[int, str, str, str, str, Path]],
) -> None:
    semaphore = asyncio.Semaphore(4)
    tasks = [
        _synthesize_edge_chunk(
            text=text,
            voice=voice,
            rate=rate,
            pitch=pitch,
            output_path=path,
            semaphore=semaphore,
        )
        for (_, text, voice, rate, pitch, path) in plan
    ]
    await asyncio.gather(*tasks)


def _floats_to_segment(bl: List[float], br: List[float]) -> Any:
    from pydub import AudioSegment  # type: ignore

    pcm = stereo_floats_to_pcm16(bl, br)
    return AudioSegment(data=pcm, sample_width=2, frame_rate=SAMPLE_RATE, channels=2)


def _scale_envelope_segment(
    bl: List[float],
    br: List[float],
    envelope_fn: Any,
) -> Any:
    """按时间包络曲线平滑缩放双声道浮点音轨并转为 pydub AudioSegment。"""
    n = min(len(bl), len(br))
    out_l = [0.0] * n
    out_r = [0.0] * n
    for i in range(n):
        g = float(envelope_fn(i / SAMPLE_RATE))
        out_l[i] = bl[i] * g
        out_r[i] = br[i] * g
    return _floats_to_segment(out_l, out_r)


def _classify_sections(sections_in_order: List[str]) -> Tuple[str, str]:
    """识别片头板块名与片尾板块名（用于精准套用早咖啡片头/片尾与 4 号正片铺底）。"""
    if not sections_in_order:
        return "", ""
    intro_sec = sections_in_order[0]
    outro_sec = ""
    if len(sections_in_order) >= 2:
        last_sec = sections_in_order[-1]
        if any(k in last_sec.lower() for k in ("收尾", "结语", "结束", "再见", "outro")):
            outro_sec = last_sec
        elif len(sections_in_order) >= 3:
            outro_sec = last_sec
    return intro_sec, outro_sec


def synthesize_podcast_audio(
    dialogue: List[DialogueLine],
    output_mp3_path: Path,
    podcast_cfg: Dict[str, Any],
    episode_title: str = "",
) -> Tuple[int, int]:
    """将双人对话逐字稿合成为带早咖啡片头/片尾、马林巴转场与 4 号温暖正文铺底的双声道 MP3。"""
    from pydub import AudioSegment  # type: ignore

    hosts_cfg = podcast_cfg.get("hosts", {})
    host_a_cfg = hosts_cfg.get("host_a", {})
    host_b_cfg = hosts_cfg.get("host_b", {})

    audio_cfg = podcast_cfg.get("audio", {})
    bitrate = str(audio_cfg.get("bitrate", "128k"))
    sample_rate = int(audio_cfg.get("sample_rate", SAMPLE_RATE))
    channels = int(audio_cfg.get("channels", 2))
    pause_same_ms = int(audio_cfg.get("pause_same_speaker_ms", 220))
    pause_switch_ms = int(audio_cfg.get("pause_speaker_switch_ms", 400))
    target_dbfs = float(audio_cfg.get("target_dbfs", -16.0))

    bgm_cfg = audio_cfg.get("bgm", {})
    bgm_enabled = bool(bgm_cfg.get("enabled", True))
    intro_lead_sec = float(bgm_cfg.get("intro_lead_sec", 2.6))
    intro_full_gain = float(bgm_cfg.get("intro_full_gain", 0.58))
    intro_duck_gain = float(bgm_cfg.get("intro_duck_gain", 0.13))
    body_bed_gain = float(bgm_cfg.get("body_bed_gain", 0.058))
    outro_duck_gain = float(bgm_cfg.get("outro_duck_gain", 0.14))
    outro_tail_gain = float(bgm_cfg.get("outro_tail_gain", 0.52))
    outro_tail_sec = float(bgm_cfg.get("outro_tail_sec", 4.2))

    output_mp3_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="cyber_doujiang_tts_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        chunk_meta: List[Tuple[str, str, Path]] = []
        synth_plan: List[Tuple[int, str, str, str, str, Path]] = []

        idx = 0
        for line in dialogue:
            voice_cfg = host_b_cfg if line.speaker == "host_b" else host_a_cfg
            voice = str(
                voice_cfg.get(
                    "voice",
                    "zh-CN-XiaoxiaoNeural"
                    if line.speaker == "host_b"
                    else "zh-CN-YunyangNeural",
                )
            )
            rate = str(voice_cfg.get("rate", "+2%" if line.speaker == "host_b" else "+1%"))
            pitch = str(voice_cfg.get("pitch", "+0Hz"))

            for sub_text in split_long_text(line.text):
                chunk_path = tmp_dir / f"chunk_{idx:04d}.mp3"
                synth_plan.append((idx, sub_text, voice, rate, pitch, chunk_path))
                chunk_meta.append((line.speaker, line.section, chunk_path))
                idx += 1

        if not synth_plan:
            raise RuntimeError("对话内容为空，无法合成音频")

        logger.info("开始调用 Edge-TTS 合成 %d 个语音片段...", len(synth_plan))
        asyncio.run(_synthesize_all_edge_chunks(synth_plan))

        sections_order: List[str] = []
        for _, sec, _ in chunk_meta:
            if not sections_order or sections_order[-1] != sec:
                sections_order.append(sec)
        intro_sec, outro_sec = _classify_sections(sections_order)

        stinger_seg = (
            _floats_to_segment(*render_transition_stinger()) if bgm_enabled else None
        )
        stinger_ms = len(stinger_seg) if stinger_seg is not None else 0

        cursor_ms = int(intro_lead_sec * 1000) if bgm_enabled else 350
        voice_events: List[Tuple[int, Any]] = []
        stinger_positions_ms: List[int] = []
        body_spans_ms: List[Tuple[int, int]] = []

        prev_speaker = ""
        prev_section = ""
        intro_end_ms = cursor_ms
        outro_start_ms = -1
        cur_body_start_ms = -1

        for speaker, section, chunk_path in chunk_meta:
            seg = AudioSegment.from_mp3(str(chunk_path))
            seg = seg.set_frame_rate(sample_rate).set_channels(2)
            if seg.dBFS != float("-inf"):
                gain_db = max(min(target_dbfs - seg.dBFS, 12.0), -12.0)
                seg = seg.apply_gain(gain_db)
            seg = seg.pan(-0.08 if speaker == "host_a" else 0.08)

            if prev_section and section != prev_section:
                if cur_body_start_ms >= 0:
                    body_spans_ms.append((cur_body_start_ms, cursor_ms))
                    cur_body_start_ms = -1

                if section == outro_sec:
                    cursor_ms += 550
                    outro_start_ms = max(0, cursor_ms - 400)
                else:
                    if bgm_enabled and stinger_seg is not None:
                        cursor_ms += 350
                        stinger_positions_ms.append(cursor_ms)
                        cursor_ms += stinger_ms + 180
                    else:
                        cursor_ms += 850
                    cur_body_start_ms = cursor_ms
            elif prev_speaker:
                cursor_ms += pause_switch_ms if speaker != prev_speaker else pause_same_ms
            elif section != intro_sec and section != outro_sec:
                cur_body_start_ms = cursor_ms

            voice_events.append((cursor_ms, seg))
            cursor_ms += len(seg)
            if section == intro_sec:
                intro_end_ms = cursor_ms
            prev_speaker = speaker
            prev_section = section

        if cur_body_start_ms >= 0:
            body_spans_ms.append((cur_body_start_ms, cursor_ms))

        voice_end_ms = cursor_ms
        total_ms = voice_end_ms + (int(outro_tail_sec * 1000) if bgm_enabled else 600)

        logger.info("正在进行双声道母带混音（早咖啡片头/片尾 + 4号温暖正文铺底 + 马林巴转场）...")
        master = AudioSegment.silent(duration=total_ms, frame_rate=sample_rate).set_channels(2)

        if bgm_enabled:
            intro_end_sec = intro_end_ms / 1000.0
            intro_bgm_dur = intro_end_sec + 1.8
            ib_l, ib_r = render_intro_outro_bgm(intro_bgm_dur)

            def _intro_env(t: float) -> float:
                if t < 0.4:
                    return intro_full_gain * (t / 0.4)
                if t < 2.1:
                    return intro_full_gain
                if t < 2.8:
                    frac = (t - 2.1) / 0.7
                    return intro_full_gain * (1.0 - frac) + intro_duck_gain * frac
                if t < intro_end_sec - 0.3:
                    return intro_duck_gain
                if t < intro_end_sec + 1.4:
                    return intro_duck_gain * max(0.0, 1.0 - (t - (intro_end_sec - 0.3)) / 1.7)
                return 0.0

            intro_seg = _scale_envelope_segment(ib_l, ib_r, _intro_env)
            master = master.overlay(intro_seg, position=0)

            if body_spans_ms and body_bed_gain > 0:
                bed_loop_seg = _floats_to_segment(*render_body_bed_loop())
                bed_loop_seg = bed_loop_seg.apply_gain(_gain_to_db(body_bed_gain))
                loop_len = len(bed_loop_seg)
                for span_start_ms, span_end_ms in body_spans_ms:
                    s_start = max(0, span_start_ms - 250)
                    s_end = min(total_ms, span_end_ms + 450)
                    span_dur = s_end - s_start
                    if span_dur <= 500:
                        continue
                    repeats = (span_dur // loop_len) + 2
                    bed_track = (bed_loop_seg * repeats)[:span_dur]
                    bed_track = bed_track.fade_in(min(800, span_dur // 3)).fade_out(
                        min(900, span_dur // 3)
                    )
                    master = master.overlay(bed_track, position=s_start)

            if stinger_seg is not None:
                for pos_ms in stinger_positions_ms:
                    master = master.overlay(stinger_seg, position=pos_ms)

            if outro_start_ms < 0:
                outro_start_ms = max(0, voice_end_ms - 4000)
            outro_dur_sec = (total_ms - outro_start_ms) / 1000.0
            if outro_dur_sec > 1.0:
                ob_l, ob_r = render_intro_outro_bgm(outro_dur_sec)
                voice_rel_end = max(0.5, (voice_end_ms - outro_start_ms) / 1000.0)

                def _outro_env(t: float) -> float:
                    if t < 1.5:
                        return outro_duck_gain * (t / 1.5)
                    if t < voice_rel_end - 0.2:
                        return outro_duck_gain
                    if t < voice_rel_end + 0.8:
                        frac = (t - (voice_rel_end - 0.2)) / 1.0
                        return outro_duck_gain * (1.0 - frac) + outro_tail_gain * frac
                    if t < outro_dur_sec - 1.4:
                        return outro_tail_gain
                    return outro_tail_gain * max(0.0, (outro_dur_sec - t) / 1.4)

                outro_seg = _scale_envelope_segment(ob_l, ob_r, _outro_env)
                master = master.overlay(outro_seg, position=outro_start_ms)

        for pos_ms, voice_seg in voice_events:
            master = master.overlay(voice_seg, position=pos_ms)

        master = master.set_frame_rate(sample_rate).set_channels(channels)

        tags = {
            "title": episode_title or podcast_cfg.get("podcast", {}).get("title", "赛博豆浆油条"),
            "artist": podcast_cfg.get("podcast", {}).get("author", "阿乐 & AI 晨间编辑部"),
            "album": podcast_cfg.get("podcast", {}).get("title", "赛博豆浆油条"),
            "genre": "Podcast",
        }
        master.export(
            str(output_mp3_path),
            format="mp3",
            bitrate=bitrate,
            tags=tags,
        )

    duration_seconds = int(round(len(master) / 1000.0))
    file_size_bytes = os.path.getsize(output_mp3_path)
    logger.info(
        "音频合成完成：%s（时长 %d 分 %02d 秒，大小 %.2f MB）",
        output_mp3_path.name,
        duration_seconds // 60,
        duration_seconds % 60,
        file_size_bytes / (1024 * 1024),
    )
    return duration_seconds, file_size_bytes
