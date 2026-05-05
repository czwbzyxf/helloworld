@echo off
chcp 65001 >nul
echo ========================================
echo   Push to Gitee and GitHub
echo ========================================
echo.
echo This script will push your code to both:
echo - Gitee: https://gitee.com/czwbCZWB/Hsahing
echo - GitHub: https://github.com/czwbzyxf/helloworld
echo.
pause

cd /d "%~dp0"

echo.
echo ========================================
echo Step 1: Push to Gitee
echo ========================================
echo.
git push origin main
if %ERRORLEVEL% EQU 0 (
    echo ✓ Gitee push successful!
) else (
    echo ✗ Gitee push failed
    pause
    exit /b 1
)
echo.

echo ========================================
echo Step 2: Push to GitHub
echo ========================================
echo.
git push github main
if %ERRORLEVEL% EQU 0 (
    echo ✓ GitHub push successful!
) else (
    echo ✗ GitHub push failed
    echo.
    echo Possible reasons:
    echo 1. Need to authenticate with GitHub
    echo 2. Incorrect credentials
    echo 3. Need Personal Access Token
    echo.
    echo See: GitHub 推送配置指南.md
)
echo.

echo ========================================
echo Summary
echo ========================================
echo.
echo Repositories updated:
echo ✓ Gitee: https://gitee.com/czwbCZWB/Hsahing
echo %ERRORLEVEL%==0 && (echo ✓ GitHub: https://github.com/czwbzyxf/helloworld) || (echo ✗ GitHub: https://github.com/czwbzyxf/helloworld)
echo.
echo ========================================
pause
