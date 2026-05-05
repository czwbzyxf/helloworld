@echo off
chcp 65001 >nul
echo ========================================
echo   SSH 方式推送配置脚本
echo ========================================
echo.
echo 本脚本将帮助您配置 SSH 方式推送到 Gitee
echo.
echo 步骤说明：
echo 1. 生成 SSH 密钥
echo 2. 显示公钥内容（需要复制到 Gitee）
echo 3. 测试 SSH 连接
echo 4. 修改远程仓库地址
echo 5. 推送代码
echo.
pause

cd /d "%~dp0"

echo.
echo ========================================
echo 步骤 1: 生成 SSH 密钥
echo ========================================
echo.
echo 提示：连续按 3 次回车使用默认设置
echo.
ssh-keygen -t rsa -b 4096 -C "1806597846@qq.com"
echo.

echo ========================================
echo 步骤 2: 查看公钥内容
echo ========================================
echo.
echo 请复制以下全部内容（从 ssh-rsa 开始到邮箱结束）：
echo.
type C:\Users\18065\.ssh\id_rsa.pub
echo.
echo ========================================
echo.
echo 下一步操作：
echo 1. 复制上面的公钥内容
echo 2. 打开浏览器访问：https://gitee.com/login
echo 3. 登录账号：czwbCZWB
echo 4. 进入：设置 ^> SSH 公钥 ^> 添加公钥
echo 5. 粘贴公钥内容并保存
echo.
pause

echo.
echo ========================================
echo 步骤 3: 测试 SSH 连接
echo ========================================
echo.
ssh -T git@gitee.com
echo.
echo 如果看到 "Hi czwbCZWB! You've successfully authenticated" 说明成功！
echo.
pause

echo.
echo ========================================
echo 步骤 4: 修改远程仓库地址
echo ========================================
echo.
git remote set-url origin git@gitee.com:czwbCZWB/Hsahing.git
echo 远程仓库地址已修改为 SSH 方式
echo.
git remote -v
echo.
pause

echo.
echo ========================================
echo 步骤 5: 推送代码
echo ========================================
echo.
echo 现在开始推送代码到 Gitee...
echo.
git push origin main
echo.
if %ERRORLEVEL% EQU 0 (
    echo ========================================
    echo ✓ 推送成功！
    echo ========================================
    echo.
    echo 访问仓库查看：
    echo https://gitee.com/czwbCZWB/Hsahing
) else (
    echo ========================================
    echo ✗ 推送失败
    echo ========================================
    echo.
    echo 可能的原因：
    echo 1. SSH 公钥未正确添加到 Gitee
    echo 2. SSH 连接测试失败
    echo 3. 网络连接问题
    echo.
    echo 请参考 解决推送问题完整指南.md 获取帮助
)
echo.
pause
