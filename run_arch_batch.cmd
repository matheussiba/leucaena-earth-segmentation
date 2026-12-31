@echo off
REM Suite sequencial controlada IGARSS (Estudo de Patches + Benchmark de Arquiteturas + Avaliacao Holdout Dupla).
REM Ver scripts/phd-run/run_arch_batch.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\phd-run\run_arch_batch.ps1" %*
exit /b %ERRORLEVEL%
