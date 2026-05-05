@echo off
chcp 65001 >nul
echo ========================================
echo   Git 推送状态验证工具
echo ========================================
echo.

cd /d "%~dp0"

echo [1/6] 检查本地 Git 状态...
git status >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    echo ✓ Git 仓库正常
) else (
    echo ✗ Git 仓库异常
    pause
    exit /b 1
)
echo.

echo [2/6] 检查远程仓库配置...
git remote -v | findstr origin
if %ERRORLEVEL% EQU 0 (
    echo ✓ 远程仓库已配置
) else (
    echo ✗ 远程仓库未配置
    pause
    exit /b 1
)
echo.

echo [3/6] 检查本地提交历史...
git log --oneline -5
echo.

echo [4/6] 检查远程分支状态...
git fetch origin >nul 2>&1
git branch -r | findstr origin/main >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    echo ✓ 远程分支存在
) else (
    echo ✗ 远程分支不存在（尚未推送）
)
echo.

echo [5/6] 比较本地与远程差异...
git rev-parse main > "%TEMP%\local_commit.txt"
git rev-parse origin/main 2>nul > "%TEMP%\remote_commit.txt"
if exist "%TEMP%\remote_commit.txt" (
    set /p LOCAL=<"%TEMP%\local_commit.txt"
    set /p REMOTE=<"%TEMP%\remote_commit.txt"
    if "%LOCAL%"=="%REMOTE%" (
        echo ✓ 本地与远程已同步
    ) else (
        echo ✗ 本地有 %LOCAL% 未推送的提交
    )
    del "%TEMP%\local_commit.txt" "%TEMP%\remote_commit.txt"
) else (
    echo ✗ 远程仓库为空，需要首次推送
)
echo.

echo [6/6] 检查工作区状态...
git status --porcelain > "%TEMP%\git_status.txt"
if exist "%TEMP%\git_status.txt" (
    for %%L in ("%TEMP%\git_status.txt") do (
        if %%~zL==0 (
            echo ✓ 工作区干净，所有更改已提交
        ) else (
            echo ⚠ 工作区有未提交的更改
            git status --short
        )
    )
    del "%TEMP%\git_status.txt"
)
echo.

echo ========================================
echo   验证总结
echo ========================================
echo.

git branch -r | findstr origin/main >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    echo ✓ 推送状态：已成功推送到 Gitee
    echo.
    echo 访问仓库查看：
    echo https://gitee.com/czwbCZWB/Hsahing
) else (
    echo ✗ 推送状态：尚未推送到 Gitee
    echo.
    echo 请选择以下方法推送：
    echo.
    echo 方法 1: 运行 push_to_gitee.bat
    echo 方法 2: 执行 git push origin main
    echo 方法 3: 参考 GITEE_PUSH_GUIDE.md 使用 SSH 方式
    echo.
)
echo ========================================
echo.
pause
