@echo off
REM ===========================================================================
REM  Рендер диаграммы архитектуры из docs\architecture.dot
REM
REM  ВАЖНО: dot падает (access violation), если .dot начинается с UTF-8 BOM.
REM  Поэтому здесь файл читается и перезаписывается БЕЗ BOM перед рендером.
REM ===========================================================================
setlocal
set "DOT=%~dp0..\docs\architecture.dot"
set "OUT=%~dp0..\docs"

where dot >nul 2>nul
if errorlevel 1 (
    echo [ошибка] не найден dot.exe. Установите Graphviz и добавьте bin в PATH.
    exit /b 1
)

REM --- снять BOM, если он есть (пишем через PowerShell без BOM) ---
powershell -NoProfile -Command ^
  "$p='%DOT%'; $t=[IO.File]::ReadAllText($p); $t=$t.TrimStart([char]0xFEFF); [IO.File]::WriteAllText($p,$t,(New-Object Text.UTF8Encoding($false)))"

echo Рендер SVG...
dot -Tsvg "%DOT%" -o "%OUT%\architecture.svg"
if errorlevel 1 goto :fail

echo Рендер PNG...
dot -Tpng -Gdpi=120 "%DOT%" -o "%OUT%\architecture.png"
if errorlevel 1 goto :fail

echo.
echo Готово:
echo   %OUT%\architecture.svg
echo   %OUT%\architecture.png
exit /b 0

:fail
echo [ошибка] dot завершился с кодом %errorlevel%.
exit /b 1
