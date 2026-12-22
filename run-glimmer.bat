@echo off
setlocal
set MODEL_DIR=%USERPROFILE%\Models\Muse-Glimmer-1.5-30B-Betelgeuse-GGUF
if not exist "%MODEL_DIR%\Muse-Glimmer-1.5-30B-FQ4-G256.gguf" (
  mkdir "%MODEL_DIR%\drafts" 2>nul
  curl -L -o "%MODEL_DIR%\Muse-Glimmer-1.5-30B-FQ4-G256.gguf" https://huggingface.co/Betelgeuse-AI/Muse-Glimmer-1.5-30B-Betelgeuse-GGUF/resolve/main/Muse-Glimmer-1.5-30B-FQ4-G256.gguf || (echo FAILED & pause & exit /b 1)
  curl -L -o "%MODEL_DIR%\drafts\Muse-Glimmer-DFlash-mix.gguf" https://huggingface.co/Betelgeuse-AI/Muse-Glimmer-1.5-30B-Betelgeuse-GGUF/resolve/main/drafts/Muse-Glimmer-DFlash-mix.gguf || (echo FAILED & pause & exit /b 1)
)
"%~dp0Betelgeuse\build-win89\bin\bel-server.exe" -m "%MODEL_DIR%\Muse-Glimmer-1.5-30B-FQ4-G256.gguf" -c 262144 --parallel 1 --host 127.0.0.1 --port 18080 --temp 0 --glimmer-mode agent --glimmer-draft "%MODEL_DIR%\drafts\Muse-Glimmer-DFlash-mix.gguf"
pause
endlocal
