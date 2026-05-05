@echo off
chcp 65001 >nul
echo ========================================
echo   Push to GitHub
echo ========================================
echo.
echo This script will help you push code to GitHub
echo.
echo Repository: https://github.com/czwbzyxf/helloworld.git
echo.
pause

cd /d "%~dp0"

echo.
echo ========================================
echo Pushing to GitHub...
echo ========================================
echo.
echo Note: You will be prompted for GitHub credentials
echo - Username: czwbzyxf
echo - Password: Your GitHub password or Personal Access Token
echo.
git push github main
echo.
if %ERRORLEVEL% EQU 0 (
    echo ========================================
    echo SUCCESS: Push to GitHub completed!
    echo ========================================
    echo.
    echo View your repository:
    echo https://github.com/czwbzyxf/helloworld
) else (
    echo ========================================
    echo FAILED: Push to GitHub failed
    echo ========================================
    echo.
    echo Possible reasons:
    echo 1. Incorrect username or password
    echo 2. GitHub account has two-factor authentication
    echo 3. Network issues
    echo.
    echo Solutions:
    echo - Use Personal Access Token instead of password
    echo - Or setup SSH key for GitHub
    echo.
    echo For SSH setup, see: GitHub_SSH_Setup.md
)
echo.
pause
