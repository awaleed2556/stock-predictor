@echo off
REM Runs the KSE-100 bot without a window and logs to output\log.txt
cd /d "%~dp0"
if not exist output mkdir output
echo ==== %date% %time% ==== >> output\log.txt
call npm start -- --headless >> output\log.txt 2>&1
