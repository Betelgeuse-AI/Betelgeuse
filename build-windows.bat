@echo off
rem Betelgeuse Glimmer Windows sm_89 build (RTX 4060 Ti 16GB)
rem Prerequisites: VS2022 C++ workload, CUDA 12.x toolkit, CMake, Ninja, Git
setlocal
set SRC=%~dp0Betelgeuse
set BASIN=%~dp0basinkv
if not exist "%SRC%\.git" (
  git clone https://github.com/Betelgeuse-AI/Betelgeuse "%SRC%" || (echo FAILED & pause & exit /b 1)
)
if not exist "%BASIN%\.git" (
  git clone https://github.com/zellige-ai/basinkv "%BASIN%" || (echo FAILED & pause & exit /b 1)
  git -C "%BASIN%" config core.autocrlf false

git -C "%BASIN%" checkout -f b57cbb9e32d259c71356d2ab4ae47db08f2a8854 || (echo FAILED & pause & exit /b 1)
)
git -C "%BASIN%" config core.autocrlf false

git -C "%BASIN%" checkout -f b57cbb9e32d259c71356d2ab4ae47db08f2a8854 || (echo FAILED & pause & exit /b 1)
git -C "%BASIN%" checkout-index -f -a

rem Apply patch (skip if already applied)
git -C "%SRC%" apply --check "%~dp0betelgeuse-win89.patch" 2>nul && git -C "%SRC%" apply "%~dp0betelgeuse-win89.patch"
xcopy /E /Y /Q "%~dp0patched\*" "%SRC%\"

if not exist "%~dp0ninja.exe" (
  curl -L -o "%~dp0ninja.zip" https://github.com/ninja-build/ninja/releases/download/v1.13.2/ninja-win.zip || (echo FAILED & pause & exit /b 1)
  pushd "%~dp0" && tar -xf ninja.zip && popd || (echo FAILED & pause & exit /b 1)
)
set PATH=%~dp0;%PATH%
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
findstr /C:"Visual Studio" "%SRC%\build-win89\CMakeCache.txt" >nul 2>nul && rmdir /S /Q "%SRC%\build-win89"
cmake -S "%SRC%" -B "%SRC%\build-win89" -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DGGML_CUDA=ON -DBUILD_SHARED_LIBS=OFF -DCMAKE_CUDA_ARCHITECTURES=89 -DGGML_CUDA_ARCHITECTURES=89 ^
  -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_AVX512=OFF ^
  -DLLAMA_BUILD_IS_DEV=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF ^
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF ^
  -DBEL_GLIMMER_BASINKV="%BASIN%" || (echo FAILED & pause & exit /b 1)
cmake --build "%SRC%\build-win89" --target llama-server llama-cli || (echo FAILED & pause & exit /b 1)
echo Built: %SRC%\build-win89\bin\bel-server.exe
pause
endlocal
