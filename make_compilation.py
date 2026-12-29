import asyncio
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import edge_tts
import requests
from faster_whisper import WhisperModel
from google import genai
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from groq import Groq
from gtts import gTTS

URLS_FILE = Path("urls.txt")
WORK_DIR = Path("compilation_work")
FINAL_VIDEO = Path("final_top10_compilation.mp4")

# --- TUNING ---
TARGET_CLIP_MIN = 50.0     # seconds (min per moment)
TARGET_CLIP_MAX = 70.0     # seconds (max per moment)
TARGET_TOTAL_SEC = 600.0   # 10 minutes minimum target
NUM_MOMENTS = 10
WHISPER_MODEL = "small.en"  # better accuracy than "tiny"


def pop_urls(max_urls: int = 5) -> list[str]:
    if not URLS_FILE.exists():
        return []
    lines = URLS_FILE.read_text(encoding="utf-8").splitlines()
    picked, remaining = [], []
    for line in lines:
        s = line.strip()
        if s and not s.startswith("#") and len(picked) < max_urls:
            picked.append(s)
        else:
            remaining.append(line)
    if picked:
        URLS_FILE.write_text("\n".join(remaining) + "\n", encoding="utf-8")
    return picked


def run_cmd(cmd: list[str]) -> None:
    print("▶", " ".join(cmd))
    subprocess.run(cmd, check=True)


def _extract_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in AI response: {text[:300]}")
    return json.loads(match.group(0))


def get_duration(video_path: Path) -> float:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(video_path)
    ]).decode().strip()
    return float(out or 180.0)


def transcribe_video(video_path: Path, model: WhisperModel) -> str:
    print(f"🎙️ Transcribing {video_path.name} with Whisper ({WHISPER_MODEL})...")
    segments, _ = model.transcribe(
        str(video_path),
        beam_size=5,
        vad_filter=True,
        condition_on_previous_text=False,
    )
    lines = []
    for seg in segments:
        lines.append(f"[{seg.start:.1f}s - {seg.end:.1f}s] {seg.text.strip()}")
    return "\n".join(lines)


def download_source_videos(urls: list[str]) -> list[dict]:
    WORK_DIR.mkdir(exist_ok=True)
    whisper = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    sources = []

    for idx, url in enumerate(urls):
        out_tmpl = str(WORK_DIR / f"src_{idx}.%(ext)s")
        is_gdrive = "drive.google.com" in url or "https://google.com" in url

        if is_gdrive:
            cmd = ["yt-dlp", "--no-playlist", "-o", out_tmpl, url]
        else:
            cmd = [
                "yt-dlp", "--no-playlist",
                "-f", "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080][ext=mp4]/best",
                "--merge-output-format", "mp4",
                "-o", out_tmpl,
                url,
            ]
            if Path("cookies.txt").exists() and Path("cookies.txt").stat().st_size > 10:
                cmd += ["--cookies", "cookies.txt"]

        try:
            run_cmd(cmd)
        except subprocess.CalledProcessError as e:
            print(f"⚠️ Failed to download {url}: {e}")
            continue

        downloaded = sorted(WORK_DIR.glob(f"src_{idx}.*"))
        video_files = [f for f in downloaded if f.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov"}]
        if not video_files:
            continue

        video_file = video_files[0]
        duration = get_duration(video_file)
        transcript = transcribe_video(video_file, whisper)

        sources.append({
            "index": idx,
            "path": str(video_file),
            "title": video_file.stem,
            "duration": duration,
            "transcript": transcript,
        })
    return sources


def ask_ai_json(prompt: str) -> dict:
    if os.environ.get("GROQ_API_KEY"):
        for groq_model in [
            "openai/gpt-oss-120b",
            "meta-llama/llama-4-scout-17b-16e-instruct",
            "llama-3.1-8b-instant",
        ]:
            try:
                print(f"⚡ Selecting moments with Groq ({groq_model})...")
                gclient = Groq(api_key=os.environ["GROQ_API_KEY"])
                chat = gclient.chat.completions.create(
                    model=groq_model,
                    messages=[{"role": "user", "content": prompt}],
                    response_format={"type": "json_object"},
                    temperature=0.5,
                )
                return _extract_json(chat.choices[0].message.content)
            except Exception as e:
                print(f"⚠️ Groq {groq_model} failed ({e}), trying next...")

    cf_account = os.environ.get("CLOUDFLARE_ACCOUNT_ID")
    cf_token = os.environ.get("CLOUDFLARE_API_TOKEN")
    if cf_account and cf_token:
        try:
            print("☁️ Selecting moments with Cloudflare AI...")
            cf_url = f"https://api.cloudflare.com/client/v4/accounts/{cf_account}/ai/run/@cf/meta/llama-3.1-8b-instruct"
            r = requests.post(
                cf_url,
                headers={"Authorization": f"Bearer {cf_token}"},
                json={
                    "messages": [
                        {"role": "system", "content": "Respond ONLY with valid JSON."},
                        {"role": "user", "content": prompt},
                    ]
                },
                timeout=180,
            )
            r.raise_for_status()
            return _extract_json(r.json()["result"]["response"])
        except Exception as e:
            print(f"⚠️ Cloudflare failed ({e}), trying Gemini...")

    api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if api_key:
        print("🤖 Selecting moments with Gemini...")
        client = genai.Client(api_key=api_key, vertexai=False)
        resp = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config={"response_mime_type": "application/json"},
        )
        return _extract_json(resp.text)

    raise RuntimeError("All AI providers (Groq, Cloudflare, Gemini) failed or no keys set!")


def plan_top_10(sources: list[dict]) -> dict:
    """
    Build a compact but complete transcript per source, chunked so AI can read all of it.
    We also precompute evenly spaced safe candidate windows so the AI can choose
    from real content instead of hallucinating timestamps.
    """
    summary_blocks = []
    for s in sources:
        dur = s["duration"]
        # chunk transcript into ~60s windows with labels
        transcript = s["transcript"]
        # Keep full transcript (capped to 12000 chars ~ enough for 20-40min videos)
        if len(transcript) > 12000:
            transcript = transcript[:6000] + "\n...\n" + transcript[-6000:]
        summary_blocks.append(
            f"=== Source {s['index']} ===\n"
            f"Title: '{s['title']}'\n"
            f"Total Duration: {dur:.1f}s\n"
            f"Transcript (timestamped):\n{transcript}\n"
        )

    prompt = f"""
You are a professional gaming YouTube editor making a 'TOP 10 BEST GTA 6 GAMEPLAY MOMENTS' compilation.
Countdown from #10 down to #1.

You are given {len(sources)} source gameplay videos with full duration and timestamped transcripts below.
Each selected moment MUST:
- Be a COMPLETE, self-contained highlight (not cut mid-action).
- Be between {TARGET_CLIP_MIN:.0f} and {TARGET_CLIP_MAX:.0f} seconds long.
- Have start_sec >= 2.0 and start_sec + duration_sec <= (source duration - 2.0).
- Not overlap with any other selected moment from the same source.
- Be spread across ALL sources (use each source where possible).

Pick exactly {NUM_MOMENTS} moments so total duration is at least {TARGET_TOTAL_SEC:.0f} seconds.

For each moment, base the timestamp on the transcript where the action happens.
If transcript is empty, choose evenly spaced segments from the source.

{chr(10).join(summary_blocks)}

Return ONLY valid JSON:
{{
  "youtube_title": "max 75 chars, includes GTA 6 Top 10",
  "youtube_description": "3-4 sentences with #GTA6 #Gaming #Top10",
  "items": [
    {{
      "rank": 10,
      "source_index": 0,
      "start_sec": 12.5,
      "duration_sec": 58.0,
      "reason": "why this moment is exciting",
      "voiceover": "1-2 energetic sentences introducing this moment (e.g., 'Coming in at number 10...')"
    }}
    ... exactly 10 items, rank 10 down to 1
  ]
}}
"""
    return ask_ai_json(prompt)


async def _edge_tts_once(text: str, voice: str, out_mp3: Path) -> None:
    communicate = edge_tts.Communicate(text, voice, rate="+5%")
    await communicate.save(str(out_mp3))


def make_voiceover(text: str, out_mp3: Path) -> None:
    voices = ["en-US-AndrewNeural", "en-US-GuyNeural", "en-US-ChristopherNeural"]
    for attempt in range(3):
        try:
            asyncio.run(_edge_tts_once(text, voices[attempt % len(voices)], out_mp3))
            if out_mp3.exists() and out_mp3.stat().st_size > 500:
                return
        except Exception as e:
            print(f"⚠️ Edge TTS attempt {attempt + 1} failed ({e}), retrying...")
            time.sleep(2 + attempt * 2)

    print("🔄 Switching to gTTS fallback voiceover...")
    tts = gTTS(text=text, lang="en", slow=False)
    tts.save(str(out_mp3))


def audio_duration(path: Path) -> float:
    try:
        out = subprocess.check_output([
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(path)
        ]).decode().strip()
        return float(out or 0.0)
    except Exception:
        return 0.0


def render_ranked_segment(
    src_path: str,
    start_sec: float,
    dur_sec: float,
    vo_mp3: Path,
    rank: int,
    out_mp4: Path,
) -> None:
    # Ensure clip is long enough to contain voiceover + full highlight
    vo_dur = audio_duration(vo_mp3)
    clip_dur = max(dur_sec, vo_dur + 2.0)
    clip_dur = min(clip_dur, 90.0)  # hard upper cap to avoid runaway

    has_audio = False
    try:
        probe = subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "a",
            "-show_entries", "stream=codec_type", "-of", "csv=p=0", src_path
        ]).decode().strip()
        has_audio = bool(probe)
    except Exception:
        has_audio = False

    # Accurate seek: -ss after -i, and use apad so audio fills full clip duration.
    if has_audio:
        filter_complex = (
            f"[0:v]scale=1920:1080:force_original_aspect_ratio=decrease,"
            f"pad=1920:1080:(ow-iw)/2:(oh-ih)/2,fps=30,"
            f"drawtext=text='#{rank}':fontcolor=white:fontsize=96:box=1:boxcolor=black@0.75:boxborderw=18:x=50:y=50[v];"
            f"[0:a]volume=0.55,apad[ga];"
            f"[1:a]volume=1.45,adelay=500|500,apad[va];"
            f"[ga][va]amix=inputs=2:duration=longest:normalize=0[a]"
        )
    else:
        filter_complex = (
            f"[0:v]scale=1920:1080:force_original_aspect_ratio=decrease,"
            f"pad=1920:1080:(ow-iw)/2:(oh-ih)/2,fps=30,"
            f"drawtext=text='#{rank}':fontcolor=white:fontsize=96:box=1:boxcolor=black@0.75:boxborderw=18:x=50:y=50[v];"
            f"[1:a]volume=1.45,adelay=500|500,apad[a]"
        )

    run_cmd([
        "ffmpeg", "-y",
        "-i", src_path,
        "-ss", f"{start_sec:.2f}",
        "-t", f"{clip_dur:.2f}",
        "-i", str(vo_mp3),
        "-filter_complex", filter_complex,
        "-map", "[v]", "-map", "[a]",
        "-t", f"{clip_dur:.2f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        str(out_mp4),
    ])


def upload_to_youtube(video_path: Path, title: str, description: str) -> str:
    token_url = "https://oauth2.googleapis.com/token"
    scope_url = "https://www.googleapis.com/auth/youtube.upload"

    creds = Credentials(
        token=None,
        refresh_token=os.environ["YOUTUBE_REFRESH_TOKEN"],
        token_uri=token_url,
        client_id=os.environ["YOUTUBE_CLIENT_ID"],
        client_secret=os.environ["YOUTUBE_CLIENT_SECRET"],
        scopes=[scope_url],
    )
    youtube = build("youtube", "v3", credentials=creds)
    body = {
        "snippet": {
            "title": title[:95],
            "description": description[:4900],
            "tags": ["GTA 6", "Gaming", "Viral Moments", "Top 10", "Gameplay"],
            "categoryId": "20",
        },
        "status": {
            "privacyStatus": "private",
            "selfDeclaredMadeForKids": False,
        },
    }
    media = MediaFileUpload(str(video_path), chunksize=8 * 1024 * 1024, resumable=True)
    req = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    response = None
    while response is None:
        _, response = req.next_chunk()
    return response["id"]


def main():
    urls = pop_urls(max_urls=5)
    if not urls:
        print("No URLs left in urls.txt. Add Google Drive or YouTube URLs and re-run.")
        sys.exit(0)

    sources = download_source_videos(urls)
    if not sources:
        raise RuntimeError("Could not download any source videos.")

    plan = plan_top_10(sources)
    segments = []
    total_planned = 0.0

    for idx, item in enumerate(plan["items"]):
        src = sources[int(item.get("source_index", 0)) % len(sources)]
        # enforce minimum duration so the video hits 10+ minutes
        requested = float(item.get("duration_sec", TARGET_CLIP_MIN))
        dur = max(TARGET_CLIP_MIN, min(TARGET_CLIP_MAX, requested))

        # If source is too short for requested clip, clamp safely
        max_possible = max(10.0, src["duration"] - 3.0)
        if dur > max_possible:
            dur = max_possible

        max_start = max(1.0, src["duration"] - dur - 2.0)
        start = max(1.0, min(max_start, float(item.get("start_sec", 5.0))))
        rank = int(item.get("rank", 10 - idx))

        vo_file = WORK_DIR / f"vo_{idx:02d}.mp3"
        seg_file = WORK_DIR / f"seg_{idx:02d}.mp4"
        make_voiceover(item["voiceover"], vo_file)

        # Ensure voiceover is long enough to keep clip pacing; if very short, loop text? no — just accept
        render_ranked_segment(src["path"], start, dur, vo_file, rank, seg_file)
        seg_dur = get_duration(seg_file)
        total_planned += seg_dur
        segments.append(seg_file)
        print(f"✅ Segment #{rank}: source {src['index']} @ {start:.1f}s for {dur:.1f}s -> {seg_file}")

    print(f"📊 Total combined duration approx: {total_planned:.1f}s")

    concat_list = WORK_DIR / "concat.txt"
    concat_list.write_text(
        "".join(f"file '{s.resolve().as_posix()}'\n" for s in segments),
        encoding="utf-8",
    )
    run_cmd([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", str(concat_list),
        "-c", "copy",
        str(FINAL_VIDEO),
    ])

    final_dur = get_duration(FINAL_VIDEO)
    print(f"🎬 Final video length: {final_dur:.1f}s ({final_dur/60:.2f} minutes)")

    vid_id = upload_to_youtube(FINAL_VIDEO, plan["youtube_title"], plan["youtube_description"])
    print(f"✅ Uploaded Compilation: https://youtu.be/{vid_id}")


if __name__ == "__main__":
    main()
