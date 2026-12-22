@echo off
setlocal
if not defined PAIR_PYTHON set "PAIR_PYTHON=python"
"%PAIR_PYTHON%" -B "%~dp0server.py" --open %*
