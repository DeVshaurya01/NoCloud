@echo off
REM Build the NoCloud native engine with MSVC. Run via: cmd.exe /c engine\build.bat
REM Reset PATH to a clean Windows default (a POSIX-style PATH from git-bash breaks cmd).
set "PATH=C:\Windows\System32;C:\Windows;C:\Windows\System32\Wbem"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >"%~dp0build\vcvars.log" 2>&1
cd /d "%~dp0"
cl /nologo /std:c++17 /O2 /EHsc /fp:precise ^
  main.cpp model.cpp qweights.cpp sampler.cpp ^
  kernels\matmul.cpp kernels\rmsnorm.cpp kernels\rope.cpp ^
  kernels\attention.cpp kernels\swiglu.cpp kernels\dequant.cpp ^
  /Fe:nocloud.exe /Fo:build\ 1>build\compile.log 2>&1
if errorlevel 1 (
  echo BUILD FAILED -- see engine\build\compile.log
  type build\compile.log
  exit /b 1
)
echo BUILD OK -^> engine\nocloud.exe
