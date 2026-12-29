import asyncio
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import edge_tts
import requests
from google import genai
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from groq import Groq

URLS_FILE = Path("urls.txt")
WORK_DIR = Path("compilation_work")
FINAL_VIDEO = Path("final_top10_compilation.mp4")
VOICE = "en-US-AndrewNeural"  # Energetic gaming narrator voice


def pop_urls(max_urls: int = 3) -> list[str]:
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
    return json.loads(match.group(0) if match else text)


def download_source_videos(urls: list[str]) -> list[dict]:
    WORK_DIR.mkdir(exist_ok=True)
    sources = []
    for idx, url in enumerate(urls):
        out_tmpl = str(WORK_DIR / f"src_{idx}.%(ext)s")
        cmd = [
            "yt-dlp",
            "--no-playlist",
            "-f", "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080][ext=mp4]/best",
            "--merge-output-format", "mp4",
            "--write-info-json",
            "--write-auto-subs",
            "--sub-lang", "en",
            "--sub-format", "vtt",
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

        mp4_path = WORK_DIR / f"src_{idx}.mp4"
        info_path = WORK_DIR / f"src_{idx}.info.json"
        vtt_path = WORK_DIR / f"src_{idx}.en.vtt"

        if not mp4_path.exists():
            continue

        info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
        duration = float(info.get("duration") or 180)
        title = info.get("title", f"Gameplay Video {idx + 1}")
        heatmap = info.get("heatmap") or []
        transcript = ""
        if vtt_path.exists():
            raw_vtt = vtt_path.read_text(encoding="utf-8", errors="ignore")
            lines = [
                re.sub(r"<[^>]+>", "", ln).strip()
                for ln in raw_vtt.splitlines()
                if ln.strip() and not ln.startswith(("WEBVTT", "Kind:", "Language:"))
            ]
            transcript = "\n".join(lines[:350])

        sources.append({
            "index": idx,
            "path": str(mp4_path),
            "title": title,
            "duration": duration,
            "heatmap": heatmap[:25],
            "transcript": transcript,
        })
    return sources


def ask_ai_json(prompt: str) -> dict:
    # 1. Try Groq first (fast, free, supports JSON mode cleanly)
    if os.environ.get("GROQ_API_KEY"):
        try:
            print("⚡ Selecting viral moments & writing countdown with Groq...")
            gclient = Groq(api_key=os.environ["GROQ_API_KEY"])
            chat = gclient.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0.7,
            )
            return _extract_json(chat.choices[0].message.content)
        except Exception as e:
            print(f"⚠️ Groq failed ({e}), trying Cloudflare Workers AI...")

    # 2. Fallback to Cloudflare Workers AI
    cf_account = os.environ.get("CLOUDFLARE_ACCOUNT_ID")
    cf_token = os.environ.get("CLOUDFLARE_API_TOKEN")
    if cf_account and cf_token:
        try:
            print("☁️ Selecting viral moments & writing countdown with Cloudflare AI...")
            cf_url = "https://cloudflare.com" + cf_account + "/ai/run/@cf/meta/llama-3.3-70b-instruct-fp8-fast"
            r = requests.post(
                cf_url,
                headers={"Authorization": f"Bearer {cf_token}"},
                json={
                    "messages": [
                        {"role": "system", "content": "Respond ONLY with valid JSON."},
                        {"role": "user", "content": prompt},
                    ]
                },
                timeout=120,
            )
            r.raise_for_status()
            return _extract_json(r.json()["result"]["response"])
        except Exception as e:
            print(f"⚠️ Cloudflare failed ({e}), trying Gemini...")

    # 3. Fallback to Gemini
    api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if api_key:
        print("🤖 Selecting viral moments & writing countdown with Gemini...")
        client = genai.Client(api_key=api_key, vertexai=api_key.startswith("AQ."))
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config={"response_mime_type": "application/json"},
        )
        return _extract_json(resp.text)

    raise RuntimeError("All AI providers (Groq, Cloudflare, Gemini) failed!")


def plan_top_10(sources: list[dict]) -> dict:
    summary_blocks = []
    for s in sources:
        summary_blocks.append(
            f"Source {s['index']}: '{s['title']}' (Duration: {s['duration']:.0f}s)\n"
            f"Most Replayed Heatmap: {json.dumps(s['heatmap'][:10])}\n"
            f"Transcript/Timestamps:\n{s['transcript'][:2500]}"
        )

    prompt = f"""
You are a hype gaming YouTuber creating a 'Top 10 Best Viral GTA 6 Gameplay Moments' compilation (counting down from #10 to #1).
Below are {len(sources)} source gameplay videos with their duration, YouTube replay heatmap, and captions:

{chr(10).join(summary_blocks)}

Pick 10 exciting, non-overlapping highlight clips across these source videos (each clip must be 12 to 22 seconds long, and start_sec + duration_sec must be less than the source video's duration).
Return ONLY valid JSON with:
1. "youtube_title": Catchy clickable YouTube title (max 75 chars, include GTA 6 / Top 10 Viral Moments).
2. "youtube_description": Engaging 3-sentence description with hashtags (#GTA6 #Gaming #Top10).
3. "items": List of 10 objects ordered from rank 10 down to rank 1:
   - "rank": integer (10 down to 1)
   - "source_index": integer (0 to {len(sources) - 1})
   - "start_sec": float (start timestamp in seconds, >= 2.0)
   - "duration_sec": float (between 12.0 and 20.0)
   - "voiceover": 1-2 short energetic sentences introducing the moment (e.g. "Coming in at number 10, check out this insane detail...")
"""
    return ask_ai_json(prompt)


async def tts_to_file(text: str, out_mp3: Path) -> None:
    communicate = edge_tts.Communicate(text, VOICE, rate="+8%")
    await communicate.save(str(out_mp3))


def render_ranked_segment(src_path: str, start_sec: float, dur_sec: float, vo_mp3: Path, rank: int, out_mp4: Path) -> None:
    filter_complex = (
        f"[0:v]scale=1920:1080:force_original_aspect_ratio=decrease,"
        f"pad=1920:1080:(ow-iw)/2:(oh-ih)/2,fps=30,"
        f"drawtext=text='#{rank}':fontcolor=white:fontsize=72:box=1:boxcolor=black@0.75:boxborderw=16:x=50:y=50[v];"
        f"[0:a]volume=0.45[ga];"
        f"[1:a]volume=1.35,apad[va];"
        f"[ga][va]amix=inputs=2:duration=first:normalize=0[a]"
    )
    run_cmd([
        "ffmpeg", "-y",
        "-ss", f"{start_sec:.2f}",
        "-t", f"{dur_sec:.2f}",
        "-i", src_path,
        "-i", str(vo_mp3),
        "-filter_complex", filter_complex,
        "-map", "[v]", "-map", "[a]",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
        "-c:a", "aac", "-b:a", "192k",
        str(out_mp4),
    ])


def upload_to_youtube(video_path: Path, title: str, description: str) -> str:
    creds = Credentials(
        token=None,
        refresh_token=os.environ["YOUTUBE_REFRESH_TOKEN"],
        token_uri="https://googleapis.com",
        client_id=os.environ["YOUTUBE_CLIENT_ID"],
        client_secret=os.environ["YOUTUBE_CLIENT_SECRET"],
        scopes=["https://googleapis.com"],
    )
    youtube = build("youtube", "v3", credentials=creds)
    body = {
        "snippet": {
            "title": title[:95],
            "description": description,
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
    urls = pop_urls(max_urls=3)
    if not urls:
        print("No URLs left in urls.txt. Add YouTube gameplay URLs and re-run.")
        sys.exit(0)

    sources = download_source_videos(urls)
    if not sources:
        raise RuntimeError("Could not download any source videos. Check YOUTUBE_COOKIES.")

    plan = plan_top_10(sources)
    segments = []
        for idx, item in enumerate(plan["items"]):
        src = sources[int(item.get("source_index", 0)) % len(sources)]
        dur = max(10.0, min(22.0, float(item.get("duration_sec", 15.0))))
        max_start = max(1.0, src["duration"] - dur - 1.0)
        start = max(1.0, min(max_start, float(item.get("start_sec", 5.0))))
        rank = int(item.get("rank", 10 - idx))

        vo_file = WORK_DIR / f"vo_{idx:02d}.mp3"
        seg_file = WORK_DIR / f"seg_{idx:02d}.mp4"
        asyncio.run(tts_to_file(item["voiceover"], vo_file))
        render_ranked_segment(src["path"], start, dur, vo_file, rank, seg_file)
        segments.append(seg_file)

    concat_list = WORK_DIR / "concat.txt"
    concat_list.write_text("".join(f"file '{s.resolve().as_posix()}'\n" for s in segments), encoding="utf-8")
    run_cmd([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", str(concat_list),
        "-c", "copy",
        str(FINAL_VIDEO),
    ])

    vid_id = upload_to_youtube(FINAL_VIDEO, plan["youtube_title"], plan["youtube_description"])
    print(f"✅ Uploaded Top {len(segments)} Compilation: https://youtu.be{vid_id}")


if __name__ == "__main__":
    main()
