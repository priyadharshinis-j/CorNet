@echo off
REM CorNet ablation under the v4 protocol, with automatic restart (resumes from the last checkpoint).
set /a n=0
:loop
python -u cornet_v4_ablation.py
if %errorlevel%==0 goto end
set /a n+=1
if %n% GEQ 50 goto end
echo [autorestart] stopped with an error - restart %n% of 50 in 30 s (Ctrl+C to cancel)
timeout /t 30
goto loop
:end
echo [autorestart] finished.
