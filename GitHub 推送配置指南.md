# GitHub 推送配置指南

## 📋 两种推送方式

### 方式 1：使用 HTTPS（简单，但每次需要认证）⭐⭐⭐

#### 快速推送

双击运行：
```
push_to_github.bat
```

**输入认证信息**：
- 用户名：`czwbzyxf`
- 密码：GitHub 密码或 Personal Access Token

⚠️ **如果开启了双因素认证**，需要使用 Personal Access Token：

#### 生成 Personal Access Token

1. 访问：`https://github.com/settings/tokens`
2. 点击 "Generate new token" → "Generate new token (classic)"
3. 填写：
   - Note: Git Push
   - Expiration: No expiration
   - Select scopes: 勾选 `repo`
4. 点击 "Generate token"
5. **复制 Token**（只显示一次）

#### 使用 Token 推送

```bash
git push github main
```
- 用户名：`czwbzyxf`
- 密码：[粘贴 Personal Access Token]

---

### 方式 2：使用 SSH（推荐，一劳永逸）⭐⭐⭐⭐⭐

#### 步骤 1：生成 GitHub SSH 密钥

```bash
ssh-keygen -t ed25519 -C "1806597846@qq.com"
```

按 3 次回车接受默认设置。

#### 步骤 2：查看公钥

```bash
type C:\Users\18065\.ssh\id_ed25519.pub
```

复制完整内容（从 `ssh-ed25519` 开始到邮箱结束）。

#### 步骤 3：添加到 GitHub

1. 访问：`https://github.com/settings/keys`
2. 点击 "New SSH key"
3. 填写：
   - Title: My Computer
   - Key type: Authentication Key
   - Key: 粘贴公钥内容
4. 点击 "Add SSH key"

#### 步骤 4：测试 SSH 连接

```bash
ssh -T git@github.com
```

**成功输出**：
```
Hi czwbzyxf! You've successfully authenticated, but GitHub does not provide shell access.
```

#### 步骤 5：修改远程地址

```bash
cd d:\OCMH_Semi_Supervise
git remote set-url github git@github.com:czwbzyxf/helloworld.git
```

#### 步骤 6：推送

```bash
git push github main
```

---

## 🚀 快速开始

### 方法 A：使用 HTTPS（最简单）

```bash
# 直接推送
git push github main
```

输入用户名和密码（或 Token）即可。

### 方法 B：使用 SSH（推荐）

按照上述步骤配置 SSH，之后推送无需密码。

---

## 📚 常用命令

### 查看远程仓库

```bash
git remote -v
```

输出：
```
github  https://github.com/czwbzyxf/helloworld.git (fetch)
github  https://github.com/czwbzyxf/helloworld.git (push)
origin  git@gitee.com:czwbCZWB/Hsahing.git (fetch)
origin  git@gitee.com:czwbCZWB/Hsahing.git (push)
```

### 同时推送到 Gitee 和 GitHub

```bash
# 推送到 Gitee
git push origin main

# 推送到 GitHub
git push github main
```

### 推送所有分支

```bash
git push github --all
```

---

## ⚠️ 常见问题

### Q1: HTTPS 推送失败

**错误**：`Authentication failed`

**解决**：
1. 确认用户名和密码正确
2. 如果开启双因素认证，使用 Personal Access Token
3. 或者切换到 SSH 方式

### Q2: SSH 连接失败

**错误**：`Permission denied (publickey)`

**解决**：
1. 确认公钥已添加到 GitHub
2. 检查 SSH 密钥文件是否存在
3. 重新测试：`ssh -T git@github.com`

### Q3: 仓库不存在

**错误**：`Repository not found`

**解决**：
1. 确认 GitHub 仓库已创建
2. 检查仓库地址：`https://github.com/czwbzyxf/helloworld`
3. 确认账号有访问权限

---

## 📞 获取帮助

1. **查看详细错误**
   ```bash
   git push -v github main
   ```

2. **检查远程地址**
   ```bash
   git remote -v
   ```

3. **测试 SSH 连接**
   ```bash
   ssh -T git@github.com
   ```

4. **访问 GitHub 帮助中心**
   - https://docs.github.com

---

**创建时间**: 2026-05-05  
**推荐方式**: SSH（方式 2）  
**预计耗时**: 5 分钟  
**成功率**: 95%+
