@echo off
chcp 65001 >nul
echo ========================================
echo   Git 推送到 Gitee 快速脚本
echo ========================================
echo.
echo 当前目录：%CD%
echo.
echo 正在检查 Git 状态...
git status
echo.
echo ========================================
echo 正在推送到 Gitee...
echo ========================================
echo.
echo 注意：系统会提示输入 Gitee 账号密码
echo - 用户名：czwbCZWB
echo - 密码：你的 Gitee 登录密码（输入时不显示）
echo.
git push origin main
echo.
echo ========================================
if %ERRORLEVEL% EQU 0 (
    echo ✓ 推送成功！
    echo ✓ 访问：https://gitee.com/czwbCZWB/Hsahing
) else (
    echo ✗ 推送失败，请检查错误信息
    echo.
    echo 可能的原因：
    echo 1. 密码输入错误
    echo 2. 网络连接问题
    echo 3. Gitee 仓库不存在
    echo.
    echo 请参考 GITEE_PUSH_GUIDE.md 获取详细帮助
)
echo ========================================
echo.
pause
