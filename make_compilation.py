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
OUTPUT_DIR = Path("outputs")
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

def collect_clips() -> list[dict]:
    clips = []
    for mp4 in sorted(OUTPUT_DIR.rglob("*.mp4")):
        if mp4.name == "video_asli.mp4" or "temp" in mp4.parts:
            continue
        clips.append({"path": str(mp4), "name": mp4.stem})
    return clips

def _extract_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return json.loads(match.group(0) if match else text)

def generate_countdown_script(clips: list[dict]) -> dict:
    clip_list = "\n".join(f"- Index {i}: {c['name']}" for i, c in enumerate(clips))
    prompt = f"""
You are a hype gaming YouTuber creating a 'Top {len(clips)} Best Viral Gameplay Moments' countdown video (from #{len(clips)} down to #1).
Here are the extracted clip filenames:
{clip_list}

Return ONLY valid JSON with:
1. "youtube_title": Catchy clickable YouTube title (max 75 chars, include GTA 6 / Viral Moments).
2. "youtube_description": Engaging 3-sentence description with timestamps and hashtags.
3. "items": A list ordered from rank {len(clips)} down to 1, where each item has:
   - "index": integer index from the list above
   - "rank": integer ({len(clips)} down to 1)
   - "voiceover": 1-2 short energetic sentences introducing the clip (e.g. "Coming in at number {len(clips)}, watch what happens when...")
"""
    # 1. Try Gemini first (automatically handles AQ. Vertex Express keys & AIza keys)
    api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if api_key:
        try:
            print("🤖 Generating countdown script with Gemini...")
            client = genai.Client(api_key=api_key, vertexai=api_key.startswith("AQ."))
            resp = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config={"response_mime_type": "application/json"},
            )
            return _extract_json(resp.text)
        except Exception as e:
            print(f"⚠️ Gemini countdown failed ({e}), trying Groq backup...")

    # 2. Fallback to Groq
    if os.environ.get("GROQ_API_KEY"):
        try:
            print("⚡ Generating countdown script with Groq backup...")
            gclient = Groq(api_key=os.environ["GROQ_API_KEY"])
            chat = gclient.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
            )
            return _extract_json(chat.choices[0].message.content)
        except Exception as e:
            print(f"⚠️ Groq countdown failed ({e}), trying Cloudflare Workers AI backup...")

    # 3. Fallback to Cloudflare Workers AI
    cf_account = os.environ.get("CLOUDFLARE_ACCOUNT_ID")
    cf_token = os.environ.get("CLOUDFLARE_API_TOKEN")
    if cf_account and cf_token:
        print("☁️ Generating countdown script with Cloudflare Workers AI backup...")
        r = requests.post(
            f"https://cloudflare.com{cf_account}/ai/run/@cf/meta/llama-3.3-70b-instruct-fp8-fast",
            headers={"Authorization": f"Bearer {cf_token}"},
            json={
                "messages": [
                    {"role": "system", "content": "Respond only with valid JSON."},
                    {"role": "user", "content": prompt},
                ]
            },
            timeout=120,
        )
        r.raise_for_status()
        raw_reply = r.json()["result"]["response"]
        return _extract_json(raw_reply)

    raise RuntimeError("Gemini, Groq, and Cloudflare all failed to generate the countdown script.")

async def tts_to_file(text: str, out_mp3: Path) -> None:
    communicate = edge_tts.Communicate(text, VOICE, rate="+8%")
    await communicate.save(str(out_mp3))

def render_ranked_segment(clip_path: str, vo_mp3: Path, rank: int, out_mp4: Path) -> None:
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
        "-i", clip_path,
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

def run_clipper(urls: list[str], clips_per_url: int, provider_args: list[str]) -> list[dict]:
    cmd = [
        sys.executable, "main.py",
        "--url", *urls,
        "--clips", str(clips_per_url),
        "--ratio", "16:9",
        "--source-height", "1080",
        "--use-dlp-subs",
        "--whisper-model", "small",
        "--no-broll",
        "--cleanup-source",
        *provider_args,
    ]
    if Path("cookies.txt").exists() and Path("cookies.txt").stat().st_size > 10:
        print("🍪 Using cookies.txt for YouTube authentication")
        cmd += ["--yt-cookies", "cookies.txt"]

    try:
        run_cmd(cmd)
    except subprocess.CalledProcessError as e:
        print(f"⚠️ main.py exited with status {e.returncode}")
    return collect_clips()

def main():
    urls = pop_urls(max_urls=3)
    if not urls:
        print("No URLs left in urls.txt. Add YouTube gameplay URLs and re-run.")
        sys.exit(0)

    clips_per_url = max(2, 10 // len(urls) + 1)

    # 1. Primary attempt: Gemini 2.5 Flash
    clips = run_clipper(urls, clips_per_url, [
        "--ai-provider", "gemini",
        "--gemini-model", "gemini-2.5-flash",
    ])

    # 2. Backup 1: Groq via LiteLLM if Gemini produced 0 clips
    if not clips and os.environ.get("GROQ_API_KEY"):
        print("⚡ Gemini produced 0 clips — retrying with Groq backup provider...")
        clips = run_clipper(urls, clips_per_url, [
            "--ai-provider", "litellm",
            "--litellm-model", "groq/llama-3.3-70b-versatile",
        ])

    # 3. Backup 2: Cloudflare Workers AI via LiteLLM if Groq also produced 0 clips
    if not clips and os.environ.get("CLOUDFLARE_ACCOUNT_ID") and os.environ.get("CLOUDFLARE_API_TOKEN"):
        print("☁️ Groq produced 0 clips — retrying with Cloudflare Workers AI backup...")
        clips = run_clipper(urls, clips_per_url, [
            "--ai-provider", "litellm",
            "--litellm-model", "cloudflare/@cf/meta/llama-3.3-70b-instruct-fp8-fast",
        ])

    clips = clips[:10]
    if not clips:
        raise RuntimeError("No clips were rendered by Gemini, Groq, or Cloudflare!")

    plan = generate_countdown_script(clips)
    work = Path("compilation_work")
    work.mkdir(exist_ok=True)

    segments = []
    for idx, item in enumerate(plan["items"]):
        clip_info = clips[item["index"] % len(clips)]
        vo_file = work / f"vo_{idx:02d}.mp3"
        seg_file = work / f"seg_{idx:02d}.mp4"
        asyncio.run(tts_to_file(item["voiceover"], vo_file))
        render_ranked_segment(clip_info["path"], vo_file, item["rank"], seg_file)
        segments.append(seg_file)

    concat_list = work / "concat.txt"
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
