@echo off
rem EdgeFit Coach - full system stop (edge streamer + dashboard)
cd /d "%~dp0.."
rem 1) ask a running dashboard to power off (stops the pipeline AND the edge streamer)
curl -s -X POST http://127.0.0.1:8000/api/power/off >nul 2>&1
timeout /t 1 /nobreak >nul
rem 2) fallback: stop the edge streamer even if the dashboard was not running
rem    (the device address comes from config.local.json / PI_* variables)
.venv\Scripts\python.exe -m server.power off >nul 2>&1
rem 3) close the dashboard
for /f "tokens=5" %%p in ('netstat -ano ^| findstr :8000 ^| findstr LISTENING') do taskkill /F /PID %%p >nul 2>&1
echo System stopped: edge streamer stopped, dashboard closed, camera released.
