"""
Record a ~2-minute narrated demo video (deliverables/SpendItRight_Demo.mp4)
of the live Spend It Right web co-pilot at http://127.0.0.1:8010.
"""
import subprocess
import time
import wave
from pathlib import Path
import imageio_ffmpeg
from playwright.sync_api import sync_playwright

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DELIVERABLES_DIR

SCENES = [
    (
        "scene1_goal",
        "Brand managers today plan creator campaigns by filtering spreadsheets and guessing on follower counts. "
        "Spend It Right replaces search forms with an AI-native co-pilot. "
        "Here, a manager states a plain-English goal: We are launching a sunscreen for college students and we have 10 lakh rupees.",
    ),
    (
        "scene2_plan",
        "Behind this single spending plan, three specialist agents worked together. "
        "Trend Scout forecast topic momentum prior to our July 2025 cutoff. "
        "Influencer Intel—our trained residual Gradient Boosting and Conformalized Quantile model—predicted next-post views "
        "and an honest 80 percent reach range. "
        "Campaign Auditor checked engagement ratios and brand fit. "
        "Every creator handle is anonymized, and simulated rupee prices are clearly labeled.",
    ),
    (
        "scene3_pushback",
        "Now the manager pushes back in plain language. "
        "First, clicking Why not on a runner-up creator gives a transparent three-agent explanation. "
        "Next, typing Cut the budget to 6 lakh rupees causes the co-pilot to re-optimize the portfolio immediately, "
        "updating expected reach, the 80 percent confidence band, and what was given up.",
    ),
    (
        "scene4_proof",
        "Let's inspect the Model Proof and Four Required Checks. "
        "Tested strictly on future posts after July 2025, Influencer Intel outperforms both the creator's recent three-post average "
        "and a zero-shot topic prior on rank correlation and median error, calibrates its 80 percent confidence band with conformal prediction, "
        "and beats naive top-creator selection in our 10 lakh rupee portfolio backtest.",
    ),
    (
        "scene5_approve",
        "Confident in the numbers and trade-offs, the manager clicks Approve Plan to lock the execution brief. "
        "That is Spend It Right—an AI-native co-pilot for creator spend.",
    ),
]


def synthesize_tts(text: str, wav_path: Path) -> float:
    safe_text = text.replace("'", "''").replace('"', '`"')
    ps = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$s.Rate = 1; "
        f"$s.SetOutputToWaveFile('{wav_path}'); "
        f"$s.Speak('{safe_text}'); "
        "$s.Dispose();"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
    with wave.open(str(wav_path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def main():
    DELIVERABLES_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = DELIVERABLES_DIR / "_demo_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate TTS narration segments
    wav_files = []
    durations = []
    for name, text in SCENES:
        wp = tmp_dir / f"{name}.wav"
        dur = synthesize_tts(text, wp)
        wav_files.append(wp)
        durations.append(dur)
        print(f"TTS {name}: {dur:.1f}s")

    total_audio = sum(durations)
    print(f"Total narration duration: {total_audio:.1f}s")

    # Concat WAVs with ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    concat_list = tmp_dir / "wavs.txt"
    concat_list.write_text("\n".join(f"file '{w.resolve().as_posix()}'" for w in wav_files), encoding="utf-8")
    full_wav = tmp_dir / "narration.wav"
    subprocess.run([ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", str(full_wav)], check=True)

    # 2. Record Playwright browser walkthrough timed to each scene
    raw_video_dir = tmp_dir / "video"
    raw_video_dir.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1280, "height": 800}, record_video_dir=str(raw_video_dir), record_video_size={"width": 1280, "height": 800})
        page = context.new_page()

        # Scene 1: Goal entry
        t0 = time.time()
        page.goto("http://127.0.0.1:8010", wait_until="networkidle")
        page.wait_for_timeout(1200)
        page.fill("#goalInput", "We are launching a sunscreen for college students and we have ₹10 lakh.")
        page.wait_for_timeout(1500)
        page.click("#btnPlan")
        page.wait_for_selector("#creatorList .creator-card", timeout=15000)
        rem = durations[0] - (time.time() - t0)
        if rem > 0:
            page.wait_for_timeout(int(rem * 1000))

        # Scene 2: Scroll through plan & creator cards
        t1 = time.time()
        page.evaluate("window.scrollTo({top: 260, behavior: 'smooth'})")
        page.wait_for_timeout(4000)
        page.evaluate("window.scrollTo({top: 620, behavior: 'smooth'})")
        page.wait_for_timeout(4000)
        page.evaluate("window.scrollTo({top: 180, behavior: 'smooth'})")
        rem = durations[1] - (time.time() - t1)
        if rem > 0:
            page.wait_for_timeout(int(rem * 1000))

        # Scene 3: Pushback ("Why not?" + "Cut the budget to ₹6,00,000")
        t2 = time.time()
        why_btn = page.locator("#runnersUpBox .runner-row button:has-text('Why not?')").first
        if why_btn.count() > 0:
            why_btn.click()
            page.wait_for_timeout(3000)
        page.fill("#pushbackInput", "Cut the budget to ₹6,00,000")
        page.wait_for_timeout(800)
        page.click("#btnRefine")
        page.wait_for_timeout(3500)
        rem = durations[2] - (time.time() - t2)
        if rem > 0:
            page.wait_for_timeout(int(rem * 1000))

        # Scene 4: Model Proof & 4 Checks modal
        t3 = time.time()
        page.evaluate("window.scrollTo({top: 0, behavior: 'smooth'})")
        page.wait_for_timeout(600)
        page.click("#btnEval")
        page.wait_for_selector("#evalModal .eval-table", timeout=10000)
        rem = durations[3] - (time.time() - t3)
        if rem > 0:
            page.wait_for_timeout(int(rem * 1000))

        # Scene 5: Close eval modal & Approve Plan
        t4 = time.time()
        page.click("#closeEval")
        page.wait_for_timeout(700)
        page.click("#btnApprove")
        page.wait_for_timeout(2000)
        rem = durations[4] - (time.time() - t4)
        if rem > 0:
            page.wait_for_timeout(int(rem * 1000))

        context.close()
        browser.close()

    webm_files = list(raw_video_dir.glob("*.webm"))
    if not webm_files:
        raise RuntimeError("No recorded webm video found!")
    webm_path = webm_files[0]

    out_mp4 = DELIVERABLES_DIR / "SpendItRight_Demo.mp4"
    subprocess.run([
        ffmpeg, "-y",
        "-i", str(webm_path),
        "-i", str(full_wav),
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        "-shortest",
        str(out_mp4),
    ], check=True)
    print(f"Created narrated demo video: {out_mp4} ({round(out_mp4.stat().st_size / (1024*1024), 2)} MB)")


if __name__ == "__main__":
    main()
