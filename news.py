"""毎朝ニュース: 収集 → 要約(Claude) → 音声化(Edge TTS) → ポッドキャストRSS生成"""
import argparse
import asyncio
import calendar
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path
from urllib.parse import quote
from xml.sax.saxutils import escape
from zoneinfo import ZoneInfo

import feedparser
import yaml

ROOT = Path(__file__).parent
DOCS = ROOT / "docs"
KEEP_EPISODES = 14
MODEL = "claude-sonnet-5-6"


def load_config():
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def window(cfg, now=None):
    tz = ZoneInfo(cfg["window"]["timezone"])
    now = now or datetime.now(tz)
    end = now.replace(hour=cfg["window"]["end_hour"], minute=0, second=0, microsecond=0)
    if now < end:  # 6時より前に実行された場合は前日分
        end -= timedelta(days=1)
    return end - timedelta(days=1), end


def clean(text):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", text or "")).strip()


def feed_urls(cat):
    urls = list(cat.get("feeds", []))
    for q in cat.get("google_news_queries", []):
        urls.append(f"https://news.google.com/rss/search?q={quote(q)}%20when:2d&hl=ja&gl=JP&ceid=JP:ja")
    return urls


def collect(cfg, start, end):
    result = {}
    for cat in cfg["categories"]:
        if not cat.get("enabled", True):
            continue
        seen, items = set(), []
        for url in feed_urls(cat):
            for e in feedparser.parse(url).entries:
                t = e.get("published_parsed") or e.get("updated_parsed")
                if not t:
                    continue
                ts = datetime.fromtimestamp(calendar.timegm(t), tz=timezone.utc)
                title = clean(e.get("title"))
                if not (start <= ts < end) or title in seen:
                    continue
                seen.add(title)
                items.append((ts, title, clean(e.get("summary"))[:300]))
        items.sort(reverse=True)
        result[cat["name"]] = items[: cfg["episode"]["max_items_per_category"]]
    return result


def build_script(cfg, news, start, end, dry=False):
    tz = ZoneInfo(cfg["window"]["timezone"])
    date_s = end.astimezone(tz).strftime("%Y年%m月%d日")
    minutes = cfg["episode"]["target_minutes"]
    material = "\n".join(
        f"■{cat}\n" + "\n".join(f"- {t}｜{s}" for _, t, s in items)
        for cat, items in news.items() if items
    )
    if not material:
        return f"おはようございます。{date_s}の毎朝ニュースです。対象期間のニュースを取得できませんでした。"
    provider = "none" if dry else cfg.get("summarizer", {}).get("provider", "none")
    key_env = {"gemini": "GEMINI_API_KEY", "claude": "ANTHROPIC_API_KEY"}.get(provider)
    if key_env and not os.environ.get(key_env):
        print(f"※ {key_env} が未設定のため、見出し読み上げモード(none)で作成します")
        provider = "none"
    if provider == "none":
        return headline_script(news, date_s)
    prompt = f"""あなたはニュース番組の女性アナウンサーです。以下の素材から、朝のラジオ向け読み上げ原稿を日本語で書いてください。

条件:
- 対象期間は{start:%m月%d日}{start:%H}時から{end:%m月%d日}{end:%H}時まで。冒頭は「おはようございます。{date_s}の毎朝ニュースです。」
- カテゴリごとに「まず政治のニュースです」のように区切り、重要度の高い順に、似た話題はまとめる
- 耳で聞いて分かる平易な「です・ます」調。専門用語は噛み砕く。1文は短く
- 全体で約{minutes}分（日本語で約{minutes * 330}文字）
- 記号・箇条書き・見出し記号・URL・英字略語の羅列は使わず、すべて読み上げ用の地の文にする
- 素材にない事実は書かない。不確かな点は「〜と伝えられています」とする
- 最後に短い締めの挨拶

素材:
{material}"""
    model = cfg["summarizer"].get("model")
    try:
        if provider == "gemini":
            return call_gemini(prompt, model or "gemini-2.5-flash")
        import anthropic
        msg = anthropic.Anthropic().messages.create(
            model=model or MODEL, max_tokens=8000, messages=[{"role": "user", "content": prompt}])
        return msg.content[0].text.strip()
    except Exception as e:  # 要約に失敗しても配信は止めず、見出し読み上げに切り替える
        detail = e.read().decode("utf-8", "replace")[:500] if hasattr(e, "read") else ""
        print(f"※ 要約に失敗したため見出し読み上げに切り替えます: {e!r} {detail}")
        return headline_script(news, date_s)


def call_gemini(prompt, model):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode()
    req = urllib.request.Request(url, body, {
        "Content-Type": "application/json", "x-goog-api-key": os.environ["GEMINI_API_KEY"]})
    for attempt, wait in enumerate((15, 45, 90, None)):  # 混雑(429/5xx)のときは待って再試行
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = json.load(r)
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or wait is None:
                raise
            print(f"※ Gemini混雑中({e.code})。{wait}秒後に再試行します ({attempt + 1}/4)")
            time.sleep(wait)


def headline_script(news, date_s):
    """LLMなし: 見出しをカテゴリごとに読み上げる(無料)"""
    lines = [f"おはようございます。{date_s}の毎朝ニュースです。"]
    for cat, items in news.items():
        if not items:
            continue
        lines.append(f"まず、{cat}のニュースです。" if len(lines) == 1 else f"続いて、{cat}のニュースです。")
        for _, title, _ in items:
            lines.append(re.sub(r"\s[-－―|｜]\s[^-－―|｜]+$", "", title).rstrip("。") + "。")
    lines.append("以上、毎朝ニュースでした。今日も良い一日をお過ごしください。")
    return "\n".join(lines)


async def synthesize(cfg, script, out):
    import edge_tts
    v = cfg["voice"]
    await edge_tts.Communicate(script, v["name"], rate=v["rate"], pitch=v["pitch"]).save(str(out))


def write_feed(cfg, episodes):
    p, base = cfg["podcast"], cfg["podcast"]["base_url"].rstrip("/")
    items = ""
    for ep in episodes:
        items += f"""
    <item>
      <title>{escape(ep['title'])}</title>
      <description>{escape(ep['description'])}</description>
      <pubDate>{ep['pubDate']}</pubDate>
      <guid isPermaLink="false">{ep['id']}</guid>
      <enclosure url="{base}/audio/{ep['file']}" length="{ep['bytes']}" type="audio/mpeg"/>
      <itunes:duration>{ep['seconds']}</itunes:duration>
    </item>"""
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">
  <channel>
    <title>{escape(p['title'])}</title>
    <link>{base}</link>
    <language>ja</language>
    <description>{escape(p['description'])}</description>
    <itunes:author>{escape(p['title'])}</itunes:author>
    <itunes:explicit>false</itunes:explicit>{items}
  </channel>
</rss>
"""
    (DOCS / "feed.xml").write_text(xml, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true", help="Claudeを使わず見出しだけで原稿を作る(動作確認用)")
    ap.add_argument("--no-audio", action="store_true", help="音声生成を省略")
    a = ap.parse_args()

    cfg = load_config()
    start, end = window(cfg)
    print(f"対象期間: {start:%Y-%m-%d %H:%M} 〜 {end:%Y-%m-%d %H:%M}")
    news = collect(cfg, start, end)
    for k, v in news.items():
        print(f"  {k}: {len(v)}件")

    script = build_script(cfg, news, start, end, dry=a.dry)
    (DOCS / "audio").mkdir(parents=True, exist_ok=True)
    stamp = end.strftime("%Y%m%d")
    (DOCS / "audio" / f"{stamp}.txt").write_text(script, encoding="utf-8")
    print(f"原稿: {len(script)}文字")
    if a.no_audio:
        return

    mp3 = DOCS / "audio" / f"{stamp}.mp3"
    asyncio.run(synthesize(cfg, script, mp3))

    idx = DOCS / "episodes.json"
    eps = json.loads(idx.read_text(encoding="utf-8")) if idx.exists() else []
    eps = [e for e in eps if e["id"] != stamp]
    eps.insert(0, {
        "id": stamp, "file": mp3.name,
        "title": f"{end:%Y年%m月%d日}の毎朝ニュース",
        "description": "、".join(k for k, v in news.items() if v) + "のニュース",
        "pubDate": format_datetime(end), "bytes": mp3.stat().st_size,
        "seconds": int(len(script) / 330 * 60),
    })
    for old in eps[KEEP_EPISODES:]:
        for ext in ("mp3", "txt"):
            (DOCS / "audio" / f"{old['id']}.{ext}").unlink(missing_ok=True)
    eps = eps[:KEEP_EPISODES]
    idx.write_text(json.dumps(eps, ensure_ascii=False, indent=1), encoding="utf-8")
    write_feed(cfg, eps)
    print("完了:", mp3)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
