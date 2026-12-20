"""核心流水线单元测试（纯 Python 标准库可独立运行，不依赖 ffmpeg 或外部 API）。"""

from __future__ import annotations

import datetime
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from src.fetcher import (
    NewsItem,
    clean_html,
    deduplicate_items,
    extract_image_from_html,
    is_similar_title,
)
from src.notifier import build_wechat_message
from src.publisher import (
    format_duration_hms,
    load_manifest,
    prune_old_episodes,
    publish_episode,
)
from src.sound_design import (
    render_body_bed_loop,
    render_intro_outro_bgm,
    render_transition_stinger,
    stereo_floats_to_pcm16,
)
from src.tts_engine import _classify_sections, split_long_text
from src.writer import (
    ArticleCard,
    DialogueLine,
    _complete_json_with_retry,
    build_fallback_dialogue_from_articles,
    build_opening_greeting,
    enforce_opening_greeting,
    extract_dialogue_fallback,
    extract_json_payload,
    sanitize_for_tts,
)


class TestFetcher(unittest.TestCase):
    def test_clean_html_strips_tags_and_truncates(self) -> None:
        raw = "<p>Hello <b>World</b> &amp; 赛博豆浆</p><script>alert(1)</script>"
        self.assertEqual(clean_html(raw), "Hello World & 赛博豆浆")
        self.assertTrue(clean_html("一" * 100, max_len=20).endswith("…"))

    def test_extract_image_from_html_skips_trackers(self) -> None:
        raw = (
            '<img src="https://example.com/pixel.gif" />'
            '<img src="https://cdn.example.com/photo.jpg" />'
        )
        self.assertEqual(extract_image_from_html(raw), "https://cdn.example.com/photo.jpg")

    def test_deduplicate_items_removes_similar_titles(self) -> None:
        items = [
            NewsItem("tech_ai", "科技", "36氪", "OpenAI 发布全新多模态模型引起行业震动", "", "https://a", "2026-12-12T01:00:00Z"),
            NewsItem("tech_ai", "科技", "少数派", "OpenAI发布全新多模态模型，引起行业震动！", "", "https://b", "2026-12-12T00:50:00Z"),
            NewsItem("tech_ai", "科技", "虎嗅", "美联储公布最新利率决议", "", "https://c", "2026-12-12T00:40:00Z"),
        ]
        self.assertTrue(is_similar_title(items[0].title, items[1].title))
        deduped = deduplicate_items(items)
        self.assertEqual(len(deduped), 2)
        self.assertEqual(deduped[0].source, "36氪")
        self.assertEqual(deduped[1].source, "虎嗅")


class TestWriterHelpers(unittest.TestCase):
    def test_opening_greeting_exact_format(self) -> None:
        template = "早安，阿乐，今天是{month}月{day}号{weekday}，接下来为你播报今天的赛博豆浆新闻。"
        greeting = build_opening_greeting(datetime.date(2026, 12, 12), template)
        self.assertEqual(
            greeting,
            "早安，阿乐，今天是12月12号星期六，接下来为你播报今天的赛博豆浆新闻。",
        )

    def test_enforce_opening_greeting_locks_first_line(self) -> None:
        expected = "早安，阿乐，今天是12月12号星期六，接下来为你播报今天的赛博豆浆新闻。"
        raw_dialogue = [
            DialogueLine("host_a", "开场", "早安，阿乐，欢迎收听今天的节目。"),
            DialogueLine("host_b", "开场", "大家好，我是油条！"),
        ]
        fixed = enforce_opening_greeting(raw_dialogue, expected)
        self.assertEqual(len(fixed), 2)
        self.assertEqual(fixed[0].speaker, "host_a")
        self.assertEqual(fixed[0].text, expected)
        self.assertEqual(fixed[1].text, "大家好，我是油条！")

    def test_sanitize_for_tts(self) -> None:
        raw = "**重点新闻**：详见 [报道原文](https://example.com/news) https://foo.bar/123"
        self.assertEqual(sanitize_for_tts(raw), "重点新闻：详见 报道原文")

    def test_extract_json_payload_handles_fences_and_trailing_comma(self) -> None:
        raw = '以下是输出：\n```json\n{"a": 1, "b": [1, 2,],}\n```'
        data = extract_json_payload(raw)
        self.assertEqual(data, {"a": 1, "b": [1, 2]})

    def test_extract_dialogue_fallback_salvages_malformed_json(self) -> None:
        broken = (
            '[{"speaker": "host_a", "section": "开场问候", "text": "早安阿乐"},\n'
            '{"speaker": "host_b", "section": "科技", "text": "第一条科技新闻"},\n'
            '{broken_unquoted_key: 123},\n'
            '{"speaker": "host_a", "section": "财经", "text": "第二条财经新闻"},\n'
            '{"speaker": "host_b", "section": "收尾", "text": "明天见"}]'
        )
        salvaged = extract_dialogue_fallback(broken)
        self.assertEqual(len(salvaged), 4)
        self.assertEqual(salvaged[0]["speaker"], "host_a")
        self.assertEqual(salvaged[3]["text"], "明天见")

    def test_complete_json_with_retry_recovers_on_second_attempt(self) -> None:
        class FlakyClient:
            def __init__(self) -> None:
                self.calls = 0

            def complete(self, sys_p: str, usr_p: str, max_tokens: int = 1000) -> str:
                self.calls += 1
                if self.calls == 1:
                    return '[{bad_json: "oops"}]'
                return '[{"speaker": "host_a", "section": "开场", "text": "成功"}]'

        fc = FlakyClient()
        result = _complete_json_with_retry(fc, "s", "u", 1000, "test", max_attempts=3)
        self.assertEqual(fc.calls, 2)
        self.assertEqual(result[0]["text"], "成功")

    def test_build_fallback_dialogue_from_articles(self) -> None:
        art = ArticleCard("art-1", "tech_ai", "科技", "测试标题", "测试摘要", "详细正文", "", "36氪", "https://a")
        lines = build_fallback_dialogue_from_articles("早安，阿乐", ["看点一"], [art])
        self.assertGreaterEqual(len(lines), 4)
        self.assertEqual(lines[0].text, "早安，阿乐")


class TestTTSHelpers(unittest.TestCase):
    def test_split_long_text_respects_sentence_boundaries(self) -> None:
        text = "第一句话很长。" * 40
        chunks = split_long_text(text, max_chars=80)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c) <= 80 for c in chunks))
        self.assertEqual("".join(chunks), text)

    def test_classify_sections_identifies_intro_and_outro(self) -> None:
        intro, outro = _classify_sections(["开场问候", "科技与 AI 动态", "财经与商业", "晨间收尾"])
        self.assertEqual(intro, "开场问候")
        self.assertEqual(outro, "晨间收尾")

    def test_sound_design_generators_produce_valid_stereo_audio(self) -> None:
        ib_l, ib_r = render_intro_outro_bgm(1.0)
        self.assertEqual(len(ib_l), len(ib_r))
        self.assertGreater(max(abs(x) for x in ib_l), 0.1)

        st_l, st_r = render_transition_stinger()
        self.assertEqual(len(st_l), len(st_r))
        self.assertGreater(len(st_l), 44100)

        bed_l, bed_r = render_body_bed_loop()
        self.assertEqual(len(bed_l), len(bed_r))
        pcm = stereo_floats_to_pcm16(st_l[:100], st_r[:100])
        self.assertEqual(len(pcm), 400)


class TestPublisherAndNotifier(unittest.TestCase):
    def test_publish_episode_generates_valid_rss_and_prunes_old(self) -> None:
        podcast_cfg = {
            "podcast": {
                "title": "赛博豆浆油条",
                "subtitle": "阿乐的每日晨间深度新闻播客",
                "description": "测试简介",
                "author": "阿乐 & AI 晨间编辑部",
                "email": "test@example.com",
                "language": "zh-cn",
                "category": "News",
                "subcategory": "Daily News",
                "explicit": False,
                "cover_filename": "cover.jpg",
            },
            "schedule": {"retention_days": 30},
        }
        base_url = "https://ale.github.io/cyber-doujiang"

        with tempfile.TemporaryDirectory() as tmp:
            docs_dir = Path(tmp) / "docs"
            episodes_dir = docs_dir / "episodes"
            episodes_dir.mkdir(parents=True)

            old_mp3 = episodes_dir / "2026-10-01.mp3"
            old_html = episodes_dir / "2026-10-01.html"
            old_mp3.write_bytes(b"old-audio")
            old_html.write_text("old-html", encoding="utf-8")

            publish_episode(
                docs_dir=docs_dir,
                date_str="2026-10-01",
                episode_title="旧单集",
                summary_one_liner="旧摘要",
                wechat_markdown="## 旧早报",
                audio_rel_path="episodes/2026-10-01.mp3",
                duration_seconds=900,
                file_size_bytes=9,
                podcast_cfg=podcast_cfg,
                site_base_url=base_url,
            )

            new_mp3 = episodes_dir / "2026-12-12.mp3"
            new_mp3.write_bytes(b"new-audio-content")

            record = publish_episode(
                docs_dir=docs_dir,
                date_str="2026-12-12",
                episode_title="赛博豆浆油条 | 12月12日：AI 与宏观热点",
                summary_one_liner="今日看点速览",
                wechat_markdown="## 🤖 科技与 AI\n- 一条重要新闻 [原文](https://example.com)",
                audio_rel_path="episodes/2026-12-12.mp3",
                duration_seconds=1085,
                file_size_bytes=14_500_000,
                podcast_cfg=podcast_cfg,
                site_base_url=base_url,
                highlights=["🔥 看点一"],
                articles=[
                    {
                        "article_id": "art-1",
                        "category_id": "tech_ai",
                        "category_name": "🤖 科技与 AI 动态",
                        "title": "中文大标题测试",
                        "summary": "这是核心摘要简介。",
                        "full_text": "第一段详细中文全文。\n\n第二段深度解读。",
                        "image_url": "https://cdn.example.com/cover.jpg",
                        "source": "The Verge",
                        "source_url": "https://example.com/story",
                    }
                ],
            )

            ep_html = (docs_dir / "episodes/2026-12-12.html").read_text(encoding="utf-8")
            self.assertIn("中文大标题测试", ep_html)
            self.assertIn("https://cdn.example.com/cover.jpg", ep_html)
            self.assertIn("点击展开详细中文全文", ep_html)
            self.assertIn("第一段详细中文全文。", ep_html)

            self.assertFalse(old_mp3.exists())
            self.assertFalse(old_html.exists())
            self.assertTrue(new_mp3.exists())
            self.assertTrue((docs_dir / "episodes/2026-12-12.html").exists())
            self.assertTrue((docs_dir / "index.html").exists())
            self.assertTrue((docs_dir / ".nojekyll").exists())

            manifest = load_manifest(docs_dir)
            self.assertEqual(len(manifest), 1)
            self.assertEqual(manifest[0]["date_str"], "2026-12-12")

            feed_xml = (docs_dir / "feed.xml").read_text(encoding="utf-8")
            root = ET.fromstring(feed_xml)
            channel = root.find("channel")
            self.assertIsNotNone(channel)
            self.assertEqual(channel.findtext("title"), "赛博豆浆油条")

            items = channel.findall("item")
            self.assertEqual(len(items), 1)
            enclosure = items[0].find("enclosure")
            self.assertIsNotNone(enclosure)
            self.assertEqual(
                enclosure.attrib["url"],
                "https://ale.github.io/cyber-doujiang/episodes/2026-12-12.mp3",
            )
            self.assertEqual(enclosure.attrib["length"], "14500000")
            self.assertEqual(enclosure.attrib["type"], "audio/mpeg")
            self.assertEqual(format_duration_hms(1085), "00:18:05")
            self.assertIn("<itunes:duration>00:18:05</itunes:duration>", feed_xml)
            self.assertIn("https://ale.github.io/cyber-doujiang/cover.jpg", feed_xml)

            msg = build_wechat_message(record, "赛博豆浆油条", base_url)
            self.assertIn("赛博豆浆油条", msg["title"])
            self.assertIn("18 分 05 秒", msg["content"])
            self.assertIn(
                "https://ale.github.io/cyber-doujiang/episodes/2026-12-12.html",
                msg["content"],
            )


if __name__ == "__main__":
    unittest.main()
