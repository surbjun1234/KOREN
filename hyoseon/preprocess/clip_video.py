import json
import subprocess
import re

from config import *


def safe_filename(name: str):

    return re.sub(r'[\\/:*?"<>|]', "_", name)


json_files = sorted(EXAMPLE_DIR.glob("*.json"))

print(f"\nJSON : {len(json_files)}개\n")

for json_path in json_files:

    with open(json_path, "r", encoding="utf-8") as f:

        data = json.load(f)

    video_path = EXAMPLE_DIR / f'{data["vido_file_nm"]}.mp4'

    if not video_path.exists():

        print(video_path.name)

        continue

    save_dir = CLIP_DIR / video_path.stem

    save_dir.mkdir(exist_ok=True)

    print("=" * 60)

    print(video_path.name)

    for gesture in data["sign_script"]["sign_gestures_strong"]:

        gloss = safe_filename(gesture["gloss_id"])

        output = save_dir / f"{gloss}.mp4"

        command = [

            str(FFMPEG),

            "-y",

            "-loglevel",

            "error",

            "-ss",

            str(gesture["start"]),

            "-i",

            str(video_path),

            "-t",

            str(gesture["end"] - gesture["start"]),

            "-c",

            "copy",

            str(output)

        ]

        subprocess.run(command)

        print(f"생성 : {output.name}")

print("\n완료")