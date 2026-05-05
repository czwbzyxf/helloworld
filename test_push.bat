@echo off
chcp 65001 >nul
echo ========================================
echo   Git 推送测试
echo ========================================
echo.

cd /d "%~dp0"

echo 测试 1: 检查 Git 是否可用...
where git
echo.

echo 测试 2: 检查远程仓库配置...
git remote -v
echo.

echo 测试 3: 检查当前状态...
git status
echo.

echo 测试 4: 检查提交历史...
git log --oneline -3
echo.

echo 测试 5: 检查远程分支...
git branch -a
echo.

echo 测试 6: 尝试推送（使用 --dry-run 测试）...
git push --dry-run origin main
echo.

echo ========================================
echo 测试完成
echo ========================================
pause
