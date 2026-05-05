@echo off
chcp 65001 >nul
echo ========================================
echo   SSH Push Setup for Gitee
echo ========================================
echo.
echo This script will help you setup SSH push to Gitee
echo.
echo Steps:
echo 1. Generate SSH key
echo 2. Display public key (copy to Gitee)
echo 3. Test SSH connection
echo 4. Change remote URL
echo 5. Push code
echo.
pause

cd /d "%~dp0"

echo.
echo ========================================
echo Step 1: Generate SSH Key
echo ========================================
echo.
echo Press Enter 3 times to accept defaults
echo.
ssh-keygen -t rsa -b 4096 -C "1806597846@qq.com"
echo.

echo ========================================
echo Step 2: View Public Key
echo ========================================
echo.
echo Copy the following content (from ssh-rsa to email):
echo.
type C:\Users\18065\.ssh\id_rsa.pub
echo.
echo ========================================
echo.
echo Next steps:
echo 1. Copy the public key above
echo 2. Open browser: https://gitee.com/login
echo 3. Login: czwbCZWB
echo 4. Go to: Settings ^> SSH Keys ^> Add SSH Key
echo 5. Paste and save
echo.
pause

echo.
echo ========================================
echo Step 3: Test SSH Connection
echo ========================================
echo.
ssh -T git@gitee.com
echo.
echo If you see "Hi czwbCZWB! You've successfully authenticated", it works!
echo.
pause

echo.
echo ========================================
echo Step 4: Change Remote URL
echo ========================================
echo.
git remote set-url origin git@gitee.com:czwbCZWB/Hsahing.git
echo Remote URL changed to SSH
echo.
git remote -v
echo.
pause

echo.
echo ========================================
echo Step 5: Push Code
echo ========================================
echo.
echo Now pushing to Gitee...
echo.
git push origin main
echo.
if %ERRORLEVEL% EQU 0 (
    echo ========================================
    echo SUCCESS: Push completed!
    echo ========================================
    echo.
    echo View your repository:
    echo https://gitee.com/czwbCZWB/Hsahing
) else (
    echo ========================================
    echo FAILED: Push failed
    echo ========================================
    echo.
    echo Possible reasons:
    echo 1. SSH key not added to Gitee correctly
    echo 2. SSH connection test failed
    echo 3. Network issues
)
echo.
pause
