import json
from config import *


json_files = sorted(EXAMPLE_DIR.glob("*.json"))

if len(json_files) == 0:
    raise FileNotFoundError("예시 폴더에 JSON 파일이 없습니다.")

print(f"JSON 파일 개수 : {len(json_files)}")

# 첫 번째 파일만 테스트
json_path = json_files[0]

print(f"\n사용 파일 : {json_path.name}")

with open(json_path, "r", encoding="utf-8") as f:
    data = json.load(f)

print("\n" + "=" * 60)
print("문장")
print(data["krlgg_sntenc"]["koreanText"])

print("\n" + "=" * 60)
print("Gloss")

for gesture in data["sign_script"]["sign_gestures_strong"]:
    print(
        f'{gesture["gloss_id"]:10}'
        f'{gesture["start"]:6.3f} ~ {gesture["end"]:6.3f}'
    )

print("\n" + "=" * 60)
print("NMS")

for key, value in data["nms_script"].items():

    if value is None:
        continue

    for item in value:
        print(
            f'{key:6}'
            f'{item["start"]:6.3f} ~ {item["end"]:6.3f}'
        )