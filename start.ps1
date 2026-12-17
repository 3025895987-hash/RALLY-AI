param(
    [ValidateRange(1,65535)][int] $Port = $(if ($env:RALLY_PORT) { [int]$env:RALLY_PORT } else { 8765 }),
    [ipaddress] $ListenAddress = '0.0.0.0'
)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8 = '1'
$env:RALLY_PORT = "$Port"
$env:RALLY_BIND = $ListenAddress.IPAddressToString
$localIp = if ($env:RALLY_BIND -eq '0.0.0.0') { '127.0.0.1' } else { $env:RALLY_BIND }
$localUrl = "http://$($localIp):$Port"
if (-not $env:RALLY_SESSION_COOKIE) { $env:RALLY_SESSION_COOKIE = 'rally_ai' }
$env:PIP_CACHE_DIR = Join-Path $PSScriptRoot '.uvcache\pip'
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'

function Show-RallyAddresses {
    Write-Host "电脑打开    $localUrl" -ForegroundColor Green
    $wifi = foreach ($nic in [Net.NetworkInformation.NetworkInterface]::GetAllNetworkInterfaces()) {
        if ($nic.OperationalStatus -ne 'Up' -or $nic.Description -match 'VirtualBox|VMware|Hyper-V|TAP-Windows') {
            continue
        }
        foreach ($entry in $nic.GetIPProperties().UnicastAddresses) {
            $ip = $entry.Address.IPAddressToString
            if ($env:RALLY_BIND -ne '0.0.0.0' -and $ip -ne $env:RALLY_BIND) { continue }
            if ($ip -match '^(10\.|192\.168\.|172\.(1[6-9]|2[0-9]|3[01])\.)') {
                "手机同网    http://$($ip):$Port  ($($nic.Name))"
            }
        }
    }
    if ($wifi) {
        $wifi | ForEach-Object { Write-Host $_ -ForegroundColor Green }
    } else {
        Write-Warning '未发现局域网地址。请连接 Wi-Fi 或打开电脑移动热点后再扫码。'
    }
}

try {
    $ports = [Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners().Port
    if ($ports -contains $Port) {
        $health = $null
        try {
            $health = Invoke-RestMethod -Uri "$localUrl/api/health" -TimeoutSec 2 -ErrorAction Stop
        } catch {}
        if ($health.ok -eq $true -and $health.maxUploadMB) {
            if ($health.vision -ne 'contact-review-mix' -or $health.reportVersion -ne 3) {
                throw "端口 $Port 已有其他服务，请用 .\start.ps1 -Port 8766 选择其他端口。"
            }
            Write-Host 'RALLY AI 已经在运行，直接打开下面的地址即可。'
            Show-RallyAddresses
            exit 0
        }
        throw "端口 $Port 已被占用。可在 PowerShell 里用 .\start.ps1 -Port 8766 选择其他端口。"
    }

    foreach ($tool in @('ffmpeg.exe', 'ffprobe.exe')) {
        if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
            throw "未找到 $tool 。请将 FFmpeg 的 bin 目录加入 PATH 后重新打开启动脚本。"
        }
    }

    if (-not (Test-Path -LiteralPath $python)) {
        if (-not (Get-Command py.exe -ErrorAction SilentlyContinue)) {
            throw '未找到 Python 启动器。请先准备 Python 3.13 和 py.exe。'
        }
        Write-Host '创建本地 Python 环境…'
        & py.exe -3.13 -m venv .venv
        if ($LASTEXITCODE) { throw '无法创建运行环境，请检查 Python 3.13 和项目目录的写入权限。' }
    }
    & $python -B -c "import importlib.util as u, sys; sys.exit(int(any(u.find_spec(m) is None for m in 'cv2 numpy fastapi uvicorn python_multipart PIL httpx pytest'.split())))"
    if ($LASTEXITCODE) {
        Write-Host '正在安装 Python 依赖…'
        & $python -m pip install -r requirements.txt
        if ($LASTEXITCODE) { throw 'Python 依赖安装失败，请检查网络和软件包源。' }
    }
    & $python -B -c 'import cv2, numpy, fastapi, uvicorn, python_multipart, PIL, backend.server'
    if ($LASTEXITCODE) { throw 'Python 组件加载失败，请检查依赖。' }
    $gpu = if ($env:RALLY_GPU_PYTHON) { $env:RALLY_GPU_PYTHON } else { $python }
    $racket = if ($env:RACKET_PYTHON) { $env:RACKET_PYTHON } else { $gpu }
    if (-not $env:RALLY_GPU_PYTHON) {
        & $python -B -c "from importlib.util import find_spec; import sys; sys.exit(int(find_spec('torch') is None))"
        if ($LASTEXITCODE) {
            Write-Host '正在安装 PyTorch…'
            & $python -m pip install torch
            if ($LASTEXITCODE) { throw 'PyTorch 安装失败，请检查网络或配置 RALLY_GPU_PYTHON。' }
        }
    }
    $env:RALLY_GPU_PYTHON = (Resolve-Path -LiteralPath $gpu).Path
    $env:RACKET_PYTHON = (Resolve-Path -LiteralPath $racket).Path
    & $gpu -B -c "import torch, numpy"
    if ($LASTEXITCODE) { throw '球路推理需要 PyTorch 和 NumPy。' }
    & $racket -B -c "import torch, numpy, cv2"
    if ($LASTEXITCODE) { throw '球拍推理需要 PyTorch、NumPy 和 OpenCV。' }
    & $gpu -B models/setup_models.py
    if ($LASTEXITCODE) { throw '模型准备失败。请检查网络或按 README.md 配置离线模型。' }

    if (-not (Test-Path -LiteralPath 'dist\index.html')) {
        if (-not (Get-Command npm.cmd -ErrorAction SilentlyContinue)) {
            throw '尚未生成网页。请准备 Node.js 和 npm 后重试。'
        }
        Write-Host '首次构建手机页面…'
        if (-not (Test-Path -LiteralPath 'node_modules\.bin\vite.cmd')) {
            & npm.cmd ci --no-audit --no-fund --cache .uvcache\npm
            if ($LASTEXITCODE) { throw '前端依赖安装失败。请检查网络和 npm 软件包源后重试。' }
        }
        & npm.cmd run build
        if ($LASTEXITCODE) { throw '页面构建失败，请查看上面的错误信息。' }
    }
    Write-Host ''
    Show-RallyAddresses
    Write-Host '启动后请保持此窗口打开。按 Ctrl+C 停止服务。'
    & $python -B -m uvicorn backend.server:app --host $env:RALLY_BIND --port $Port --no-access-log --timeout-graceful-shutdown 5
    exit $LASTEXITCODE
} catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
}
