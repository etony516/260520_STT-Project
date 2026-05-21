@echo off
cd /d "%~dp0"
echo 바탕화면에 'STT 위스퍼' 바로가기를 생성하고 있습니다...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0make_shortcut.ps1"
echo.
echo 작업이 완료되었습니다!
pause
