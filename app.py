import os
import re
import json
import streamlit as st
from pathlib import Path
from youtube_transcript_api import YouTubeTranscriptApi
from google import genai
from dotenv import load_dotenv

load_dotenv()

APP_DIR = Path(__file__).parent
CACHE_FILE = APP_DIR / "cache.json"

# ── Cache (disk) ───────────────────────────────────────────────────────────────

def load_cache() -> dict:
    if CACHE_FILE.exists():
        try:
            return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"videos": {}, "last_video_id": None}


def save_cache(cache: dict):
    CACHE_FILE.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


# ── Yardımcı Fonksiyonlar ──────────────────────────────────────────────────────

def extract_video_id(url: str):
    match = re.search(r'(?:v=|/v/|youtu\.be/|/embed/|/live/)([a-zA-Z0-9_-]{11})', url)
    return match.group(1) if match else None


def seconds_to_mmss(seconds: float) -> str:
    total = int(seconds)
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    if h:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def mmss_to_seconds(time_str: str) -> int:
    parts = time_str.strip().split(":")
    try:
        if len(parts) == 2:
            return int(parts[0]) * 60 + int(parts[1])
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
    except ValueError:
        pass
    return 0


def yt_link(video_id: str, time_str: str) -> str:
    secs = mmss_to_seconds(time_str)
    return f"https://youtube.com/watch?v={video_id}&t={secs}s"


# ── Transkript ─────────────────────────────────────────────────────────────────

def fetch_transcript(video_id: str):
    """Returns (transcript_list, detected_language_code)."""
    api = YouTubeTranscriptApi()
    for languages in [['tr'], ['tr-TR'], ['en'], ['en-US'], ['en-GB']]:
        try:
            raw = api.fetch(video_id, languages=languages)
            result = []
            for item in raw:
                try:
                    result.append({
                        'text': item['text'],
                        'start': item['start'],
                        'duration': item.get('duration', 0),
                    })
                except (TypeError, KeyError):
                    result.append({
                        'text': item.text,
                        'start': item.start,
                        'duration': getattr(item, 'duration', 0),
                    })
            lang = languages[0].split('-')[0]
            return result, lang
        except Exception:
            continue
    raise Exception("Transkript bulunamadı. Videonun altyazısı olmayabilir.")


# ── Prompt & Gemini ────────────────────────────────────────────────────────────

def build_prompt(transcript_data: list, lang: str = 'tr') -> str:
    lines = []
    for e in transcript_data:
        text = e['text'].strip().replace('\n', ' ')
        if text:
            lines.append(f"[{seconds_to_mmss(e['start'])}] {text}")
    transcript_text = '\n'.join(lines)

    if lang == 'tr':
        title_rule = "Başlıklar Türkçe olmalı. Merak uyandırıcı, soru veya güçlü ifade içermeli. Viral potansiyeli yüksek olsun."
        example = (
            '  {{"type": "tek_zaman", "start": "01:34", "title": "Besmele, hamdele, salvele"}},\n'
            '  {{"type": "shorts", "start": "03:43", "end": "04:18", "title": "Bıyık Kesmenin Ölçüsü: Dudak Hizasına Dikkat!"}},\n'
            '  {{"type": "kisa_video", "start": "03:43", "end": "09:30", "title": "Sünnete Uygun Dış Görünüş: Sakal ve Bıyık Ölçüsü Nedir?"}}'
        )
    else:
        title_rule = "Titles must be in English. Make them punchy, curiosity-driven, and optimized for viral potential — use questions, numbers, or strong statements. Think YouTube thumbnail copy."
        example = (
            '  {{"type": "tek_zaman", "start": "01:34", "title": "Opening"}},\n'
            '  {{"type": "shorts", "start": "03:43", "end": "04:18", "title": "The Rule Nobody Talks About"}},\n'
            '  {{"type": "kisa_video", "start": "03:43", "end": "09:30", "title": "What Does Islam Actually Say About Appearance?"}}'
        )

    return f"""You are a video editing assistant. Analyze the transcript below and identify all meaningful segments.

There are 3 segment types:
1. **tek_zaman** — A single timestamp (opening prayer, closing dua, intro, outro). Only "start".
2. **shorts** — Under 60 seconds, high-impact, viral-worthy moment. "start" + "end".
3. **kisa_video** — A self-contained topic, ~5 min. If longer, extract the most important ~5 min. "start" + "end".

Rules:
- The same topic can produce both a "shorts" and a "kisa_video" with overlapping timestamps — this is intentional.
- {title_rule}
- Always mark opening/closing moments as tek_zaman.
- Return ONLY valid JSON, no other text.

Example output:
```json
[
{example}
]
```

Transcript:
{transcript_text}"""


def call_gemini(prompt: str) -> list:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise Exception("GEMINI_API_KEY bulunamadı. Lütfen .env dosyasını kontrol edin.")

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )

    text = response.text.strip()
    text = re.sub(r'^```json\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'^```\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'\s*```$', '', text.strip())
    return json.loads(text.strip())


# ── Export ─────────────────────────────────────────────────────────────────────

def format_export(title: str, url: str, segments: list) -> str:
    parts = []
    if title:
        parts.append(title)
        parts.append("")
    parts.append(url)
    parts.append("")
    parts.append("")
    parts.append("")
    for seg in segments:
        if seg.get('type') == 'tek_zaman':
            parts.append(seg.get('start', ''))
        else:
            parts.append(f"{seg.get('start', '')} / {seg.get('end', '')}")
        parts.append(f"– {seg.get('title', '')}")
        parts.append("")
    return '\n'.join(parts)


# ── Callbackler ────────────────────────────────────────────────────────────────

def delete_segment(i: int):
    st.session_state.segments.pop(i)

def add_segment():
    st.session_state.segments.append({
        "type": "kisa_video", "start": "00:00", "end": "05:00", "title": "",
    })

def move_up(i: int):
    segs = st.session_state.segments
    if i > 0:
        segs[i], segs[i - 1] = segs[i - 1], segs[i]

def move_down(i: int):
    segs = st.session_state.segments
    if i < len(segs) - 1:
        segs[i], segs[i + 1] = segs[i + 1], segs[i]


# ── Ana Uygulama ───────────────────────────────────────────────────────────────

TYPE_LABELS = {
    "tek_zaman": "🔘 Tek Zaman",
    "shorts":    "🔴 Shorts",
    "kisa_video": "🔵 Kısa Video",
}


def main():
    st.set_page_config(page_title="ClipWise — YouTube Segment Analyzer", layout="wide")
    st.title("ClipWise")
    st.caption("YouTube videolarını otomatik olarak Shorts ve kısa video segmentlerine böler.")

    # ── Oturum geri yükleme (sayfa yenilenince kaybolmaz) ──
    cache = load_cache()
    if 'segments' not in st.session_state and cache.get("last_video_id"):
        last = cache["videos"].get(cache["last_video_id"])
        if last:
            st.session_state.segments  = last["segments"]
            st.session_state.analyzed_url   = last["url"]
            st.session_state.analyzed_title = last.get("title", "")
            st.session_state.video_id       = cache["last_video_id"]

    # ── Giriş ──
    c1, c2 = st.columns([3, 2])
    with c1:
        url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/live/...")
    with c2:
        video_title = st.text_input(
            "Export Başlığı",
            placeholder="örn. 13 Haziran 2025 Sohbeti",
            help="Export çıktısının en üstüne yazılır. Tarih, konu veya kanal adı olabilir.",
            key="video_title_input",
        )

    if st.button("Analiz Et", type="primary", disabled=not url):
        video_id = extract_video_id(url)
        if not video_id:
            st.error("Geçerli bir YouTube URL'i değil.")
            st.stop()

        # ── Cache kontrolü ──
        if video_id in cache.get("videos", {}):
            cached = cache["videos"][video_id]
            st.session_state.segments      = cached["segments"]
            st.session_state.analyzed_url  = cached["url"]
            st.session_state.analyzed_title = cached.get("title", video_title)
            st.session_state.video_id      = video_id
            st.success(f"Bu video daha önce analiz edilmişti — {len(cached['segments'])} bölüm cache'den yüklendi.")
            st.rerun()

        with st.spinner("Transkript çekiliyor..."):
            try:
                transcript_data, lang = fetch_transcript(video_id)
            except Exception as e:
                st.error(str(e))
                st.stop()

        st.info(f"Transkript alındı: {len(transcript_data)} satır ({lang.upper()}). Gemini analiz ediyor...")

        with st.spinner("Gemini analiz ediyor (30–60 sn sürebilir)..."):
            try:
                prompt = build_prompt(transcript_data, lang)
                segments = call_gemini(prompt)
            except Exception as e:
                st.error(f"Analiz hatası: {e}")
                st.stop()

        st.session_state.segments      = segments
        st.session_state.analyzed_url  = url
        st.session_state.analyzed_title = video_title
        st.session_state.video_id      = video_id
        st.success(f"{len(segments)} bölüm bulundu!")

    # ── Review ──
    if 'segments' not in st.session_state:
        return

    # Cache'e kaydet (her değişiklikte)
    vid = st.session_state.get("video_id", "")
    if vid:
        cache.setdefault("videos", {})[vid] = {
            "segments": st.session_state.segments,
            "url": st.session_state.get("analyzed_url", ""),
            "title": st.session_state.get("analyzed_title", "") or video_title,
        }
        cache["last_video_id"] = vid
        save_cache(cache)

    st.divider()

    segs = st.session_state.segments
    n_shorts = sum(1 for s in segs if s.get('type') == 'shorts')
    n_kisa   = sum(1 for s in segs if s.get('type') == 'kisa_video')
    n_tek    = sum(1 for s in segs if s.get('type') == 'tek_zaman')

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Toplam", len(segs))
    m2.metric("🔴 Shorts", n_shorts)
    m3.metric("🔵 Kısa Video", n_kisa)
    m4.metric("🔘 Tek Zaman", n_tek)

    st.subheader("Bölümler")

    for i, seg in enumerate(st.session_state.segments):
        c_move, c_type, c_start, c_end, c_title, c_link, c_del = st.columns(
            [0.5, 1.8, 0.8, 0.8, 3.8, 0.45, 0.4]
        )

        with c_move:
            mc1, mc2 = st.columns(2)
            mc1.button("↑", key=f"up_{i}", on_click=move_up, args=(i,),
                       disabled=(i == 0), help="Yukarı taşı")
            mc2.button("↓", key=f"dn_{i}", on_click=move_down, args=(i,),
                       disabled=(i == len(st.session_state.segments) - 1), help="Aşağı taşı")

        with c_type:
            cur = seg.get('type', 'kisa_video')
            new_type = st.selectbox(
                "tür", list(TYPE_LABELS.keys()),
                index=list(TYPE_LABELS.keys()).index(cur) if cur in TYPE_LABELS else 2,
                format_func=lambda x: TYPE_LABELS[x],
                key=f"t_{i}", label_visibility="collapsed",
            )
            st.session_state.segments[i]['type'] = new_type

        with c_start:
            val = st.text_input(
                "başl", value=seg.get('start', ''),
                key=f"s_{i}", label_visibility="collapsed", placeholder="00:00",
            )
            st.session_state.segments[i]['start'] = val

        with c_end:
            if new_type != 'tek_zaman':
                val = st.text_input(
                    "bitiş", value=seg.get('end', ''),
                    key=f"e_{i}", label_visibility="collapsed", placeholder="00:00",
                )
                st.session_state.segments[i]['end'] = val
            else:
                st.session_state.segments[i].pop('end', None)

        with c_title:
            val = st.text_input(
                "başlık", value=seg.get('title', ''),
                key=f"ti_{i}", label_visibility="collapsed", placeholder="Başlık...",
            )
            st.session_state.segments[i]['title'] = val

        with c_link:
            if vid and seg.get('start'):
                st.link_button("▶", yt_link(vid, seg['start']), help="YouTube'da aç")

        with c_del:
            st.button("🗑", key=f"d_{i}", on_click=delete_segment, args=(i,), help="Sil")

    st.button("＋ Bölüm Ekle", on_click=add_segment)

    # ── Export ──
    st.divider()
    st.subheader("Export")
    st.caption("Sağ üstteki kopyala ikonuyla panoya alabilirsin.")

    export_text = format_export(
        st.session_state.get("analyzed_title", "") or video_title,
        st.session_state.get("analyzed_url", ""),
        st.session_state.segments,
    )
    st.code(export_text, language=None)


if __name__ == "__main__":
    main()
