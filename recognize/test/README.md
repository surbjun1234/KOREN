# 손말잇기 — 실시간 한국수어 인식

## 폴더 구성

```
손말잇기/
├─ preprocess_ksl_2025.py      # MediaPipe Tasks API 랜드마크 추출 + 정규화
├─ preprocess_gloss_clips.py   # 특징 벡터(628차원) 생성 + 형태소별 클립 절단
├─ sign_transformer.py         # Shape/Motion/Context 3브랜치 Transformer 모델
├─ train_transformer.py        # 학습 (증강 포함)
├─ realtime_infer.py           # 실시간 웹캠/영상 연속 수어 인식
├─ sign_model.pt               # 학습 완료된 모델 (바로 추론 가능)
├─ models/                     # MediaPipe Tasks 모델 파일 (.task, 자동 다운로드된 것)
├─ 예시/                       # 원본 학습 영상(.mp4) + 어노테이션(.json)
├─ preprocessed_gloss/         # 전처리 완료된 학습 클립 (clips/, manifest.csv, gloss_vocab.json)
├─ requirements.txt
└─ setup.ps1                   # 최초 1회 환경 설정 스크립트
```

## 최초 설정 (PowerShell, 이 폴더에서)

```powershell
cd 손말잇기
.\setup.ps1
```

Python 3.10~3.12가 시스템에 설치되어 있어야 합니다. 스크립트가 `.venv`를 만들고 PyTorch(CPU)·MediaPipe·OpenCV·Pillow를 설치합니다.

## 실행

```powershell
# 웹캠으로 실시간 연속 수어 인식 (손을 계속 움직이며 여러 단어 시연)
.\.venv\Scripts\python.exe realtime_infer.py

# 왼손잡이인 경우
.\.venv\Scripts\python.exe realtime_infer.py --left-handed

# 영상 파일로 검증 (화면 없이 콘솔 로그만)
.\.venv\Scripts\python.exe realtime_infer.py --source "예시\VXPAKOKS250392950.mp4" --no-display

# 내 수어를 학습 데이터로 녹화 (개인화)
.\.venv\Scripts\python.exe realtime_infer.py --record 박물관1

# 재학습 (예시/ 영상으로 처음부터 전처리 다시 하고 싶을 때)
.\.venv\Scripts\python.exe preprocess_gloss_clips.py --views CLR --out preprocessed_gloss
.\.venv\Scripts\python.exe train_transformer.py --val-view none --epochs 400
```

## 현재 인식 가능 어휘 (11종)

박물관1, 표1, 아이1, 나이:3살, 후배1, 공짜2, 학교1, 아직1, 가족2, 바꾸다2, `<blank>`(전이/대기)

`<blank>`는 실제 수어가 아니라 동작 사이 전이·대기 구간을 나타내는 내부 클래스입니다.
