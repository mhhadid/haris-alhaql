@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo حارس الحقل يشتغل الآن على: http://localhost:8000
echo لا تسدين هاي النافذة. للإيقاف: Ctrl+C
start "" http://localhost:8000
"C:\Users\marwa\anaconda3\envs\pest\python.exe" -m http.server 8000
