# 손말잇기(hand) - 실행 환경 자동 설정 스크립트
# 이 폴더에서 최초 1회만 실행: .\setup.ps1
# (Python 3.9 이상이 시스템에 설치되어 있어야 합니다. python --version 으로 확인)
#
# 실행이 막히면(보안 오류) 아래처럼 실행하세요:
#   powershell -ExecutionPolicy Bypass -File .\setup.ps1

function Stop-OnError($step) {
    if ($LASTEXITCODE -ne 0) {
        Write-Host ""
        Write-Host "[실패] $step 단계에서 오류가 발생했습니다 (종료 코드 $LASTEXITCODE)." -ForegroundColor Red
        Write-Host "위에 표시된 오류 메시지를 확인하세요. 자주 나오는 원인:" -ForegroundColor Yellow
        Write-Host "  - Python이 설치되어 있지 않거나 PATH에 없음 -> python.org 에서 설치"
        Write-Host "  - 인터넷 연결 문제"
        exit 1
    }
}

Write-Host "[0/3] Python 확인..." -ForegroundColor Cyan
python --version
Stop-OnError "Python 확인"

Write-Host "[1/3] 가상환경 생성 (.venv)..." -ForegroundColor Cyan
python -m venv .venv
Stop-OnError "가상환경 생성"

Write-Host "[2/3] PyTorch(CPU) 설치..." -ForegroundColor Cyan
& ".\.venv\Scripts\python.exe" -m pip install --upgrade pip
Stop-OnError "pip 업그레이드"
& ".\.venv\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
Stop-OnError "PyTorch 설치"

Write-Host "[3/3] 나머지 패키지 설치 (mediapipe, opencv, numpy, pillow)..." -ForegroundColor Cyan
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
Stop-OnError "requirements.txt 설치"

Write-Host ""
Write-Host "[검증] 설치된 패키지가 실제로 import 되는지 확인..." -ForegroundColor Cyan
& ".\.venv\Scripts\python.exe" -c "import cv2, mediapipe, numpy, PIL, torch; print('OK: cv2', cv2.__version__, '| mediapipe', mediapipe.__version__, '| torch', torch.__version__)"
Stop-OnError "패키지 import 검증"

Write-Host ""
Write-Host "설치 완료. 다음 명령으로 실행하세요:" -ForegroundColor Green
Write-Host "  .\.venv\Scripts\python.exe realtime_infer.py          # 웹캠 실시간 인식"
Write-Host "  .\.venv\Scripts\python.exe train_transformer.py       # 재학습"
