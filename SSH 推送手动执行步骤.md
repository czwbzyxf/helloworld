# SSH 方式推送 - 手动执行步骤

## 📋 完整步骤（共 6 步）

### 步骤 1：生成 SSH 密钥

打开 **Git Bash** 或 **PowerShell**，执行：

```bash
ssh-keygen -t rsa -b 4096 -C "1806597846@qq.com"
```

**会出现 3 个提示，全部直接按回车**：

1. `Enter file in which to save the key:` → 按回车
2. `Enter passphrase:` → 按回车
3. `Enter same passphrase again:` → 按回车

**成功输出**：
```
Your identification has been saved in C:\Users\18065\.ssh\id_rsa
Your public key has been saved in C:\Users\18065\.ssh\id_rsa.pub
```

---

### 步骤 2：查看公钥内容

执行以下命令：

```bash
type C:\Users\18065\.ssh\id_rsa.pub
```

**复制完整的输出内容**，格式类似：
```
ssh-rsa AAAAB3NzaC1yc2EAAAADAQABAAACAQ...（很长的一串）... 1806597846@qq.com
```

⚠️ **重要**：从 `ssh-rsa` 开始，一直到 `1806597846@qq.com` 结束，全部复制！

---

### 步骤 3：添加公钥到 Gitee

1. **打开浏览器**，访问：`https://gitee.com/login`

2. **登录账号**：
   - 用户名：`czwbCZWB`
   - 密码：你的 Gitee 登录密码

3. **进入 SSH 公钥设置**：
   - 点击右上角头像
   - 选择"设置"
   - 左侧菜单选择"SSH 公钥"
   - 或直接访问：`https://gitee.com/profile/ssh_keys`

4. **添加公钥**：
   - 点击"添加公钥"
   - 标题：随便填，如"我的电脑"
   - 公钥内容：粘贴步骤 2 复制的内容
   - 点击"确定"

---

### 步骤 4：测试 SSH 连接

在终端执行：

```bash
ssh -T git@gitee.com
```

**成功输出**：
```
Hi czwbCZWB! You've successfully authenticated, but GITEE does not provide shell access.
```

如果看到这个输出，说明 SSH 配置成功！✅

---

### 步骤 5：修改远程仓库地址

在项目目录执行：

```bash
cd d:\OCMH_Semi_Supervise
git remote set-url origin git@gitee.com:czwbCZWB/Hsahing.git
```

**验证修改**：
```bash
git remote -v
```

应该看到：
```
origin  git@gitee.com:czwbCZWB/Hsahing.git (fetch)
origin  git@gitee.com:czwbCZWB/Hsahing.git (push)
```

---

### 步骤 6：推送代码

执行推送：

```bash
git push origin main
```

**成功输出**：
```
Enumerating objects: 123, done.
Counting objects: 100% (123/123), done.
Delta compression using up to 8 threads
Compressing objects: 100% (100/100), done.
Writing objects: 100% (123/123), 1.23 MiB | 2.34 MiB/s, done.
Total 123 (delta 50), reused 0 (delta 0), pack-reused 0
remote: Powered by GITEE.COM [1.2.3]
To gitee.com:czwbCZWB/Hsahing.git
 * [new branch]      main -> HEAD
```

---

## ✅ 验证推送成功

### 方法 1：访问 Gitee 网站

打开浏览器访问：`https://gitee.com/czwbCZWB/Hsahing`

**检查项目**：
- [ ] 能看到项目文件列表
- [ ] README.md 正确显示
- [ ] 提交历史显示最新提交
- [ ] 文件数量约 250+ 个

### 方法 2：使用 Git 命令

```bash
git fetch origin
git branch -a
```

**成功输出**：
```
* main
  remotes/origin/main
  remotes/origin/HEAD -> origin/main
```

---

## ❌ 常见问题

### Q1: ssh-keygen 命令不存在

**错误**：`ssh-keygen: command not found`

**解决**：
1. 使用 Git Bash（安装 Git 时自带）
2. 或者 Windows 10+ 自带 OpenSSH

### Q2: 添加公钥时提示"公钥已存在"

**解决**：
1. 删除 Gitee 上的旧公钥
2. 重新生成 SSH 密钥
3. 或者使用不同的密钥文件名

### Q3: SSH 连接失败

**错误**：`Permission denied (publickey)`

**解决**：
1. 确认公钥已正确添加到 Gitee
2. 检查 SSH 密钥文件是否存在
3. 重新测试：`ssh -T git@gitee.com`

### Q4: 推送失败

**错误**：`fatal: Could not read from remote repository`

**解决**：
1. 检查 SSH 连接：`ssh -T git@gitee.com`
2. 确认远程地址：`git remote -v`
3. 确认公钥已添加到 Gitee

---

## 📞 获取帮助

如果遇到问题：

1. **检查 SSH 连接**
   ```bash
   ssh -T git@gitee.com
   ```

2. **检查远程地址**
   ```bash
   git remote -v
   ```

3. **查看详细错误**
   ```bash
   git push -v origin main
   ```

4. **访问 Gitee 帮助中心**
   - https://help.gitee.com

---

**创建时间**: 2026-05-05  
**预计耗时**: 5-10 分钟  
**成功率**: 95%+
