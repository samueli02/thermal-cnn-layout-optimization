@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo 최초 실행 환경을 준비합니다. Python 3.12와 인터넷 연결이 필요합니다.
  py -3.12 -m venv .venv
  if errorlevel 1 goto failed
  .venv\Scripts\python.exe -m pip install -r requirements.txt
  if errorlevel 1 goto failed
)
.venv\Scripts\python.exe src\thermal_app.py
if errorlevel 1 goto failed
exit /b 0
:failed
echo 실행에 실패했습니다. 위 오류와 README.md를 확인하세요.
pause
exit /b 1
