"""Generate narration audio per scene with edge-tts and report durations."""
import asyncio
import os
import re
import subprocess
import sys

import edge_tts
import imageio_ffmpeg

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
HERE = os.path.dirname(os.path.abspath(__file__))
AUDIO = os.path.join(HERE, "audio")
os.makedirs(AUDIO, exist_ok=True)

VOICE = "en-US-AndrewNeural"
RATE = "+3%"

SCENES = [
    ("01_title", "This demo was made for the AWS Amplify Your Ideas Competition. This is MedThread: a medication timeline that a family caregiver can actually check."),
    ("02_problem", "When an older parent comes home from hospital, the family does not get one clean medication list. They get a discharge summary dated one day, a clinic letter dated another, a handwritten list on the fridge, and nobody has reconciled them."),
    ("03_results", "MedThread reads the dates written in the text, not the day a note was filed. Here it found two documents, six dated events, and five conflicts, using fixed rules, not a language model."),
    ("04_conflicts", "Metformin was stopped on December 18, yet it is still on the current list. Amoxicillin belongs to the same class as her recorded penicillin allergy. And the most recent blood pressure, 186 over 122, is an emergency. Every card cites the exact sentence it came from."),
    ("05_timeline", "Each sentence lands on the day it actually happened. And every date shows its source: from the sentence itself, or inherited from the line before it."),
    ("06_architecture", "The key idea is that the language model never computes a date and never decides a conflict. A deterministic TypeScript engine does that. Amazon Bedrock, with DeepSeek, can only narrate the findings that the engine already proved. And if the model is unavailable, the app still works."),
    ("07_crisis", "Before any model is called, code screens for overdose and self-harm, and answers with a fixed message and real emergency numbers. No inference, no delay."),
    ("08_negation", "And a note that says the patient denies suicidal ideation is not flagged. Negation is handled in code."),
    ("09_closing", "MedThread. Live on AWS Amplify, open source on GitHub, in the social good category. One timeline for every pill, every date, and every discharge letter."),
]


async def synth(name, text):
    out = os.path.join(AUDIO, name + ".mp3")
    com = edge_tts.Communicate(text, VOICE, rate=RATE)
    await com.save(out)
    return out


def duration(path):
    p = subprocess.run([FFMPEG, "-i", path], capture_output=True, text=True, encoding="utf-8", errors="ignore")
    m = re.search(r"Duration: (\d+):(\d+):(\d+\.\d+)", p.stderr)
    if not m:
        raise RuntimeError("no duration for " + path + "\n" + p.stderr[-300:])
    h, mi, s = m.groups()
    return int(h) * 3600 + int(mi) * 60 + float(s)


async def main():
    total = 0.0
    for name, text in SCENES:
        path = await synth(name, text)
        d = duration(path)
        total += d
        print(f"{name:18s} {d:6.2f}s  words={len(text.split())}")
    print(f"TOTAL narration: {total:.1f}s")


if __name__ == "__main__":
    asyncio.run(main())
