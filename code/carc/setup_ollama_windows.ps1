# setup_ollama_windows.ps1 — CSCI 544 Group 25: serve Qwen2.5 on this PC's RTX 4070 Ti to the Mac over the home LAN.
# Run in an Administrator PowerShell:  powershell -ExecutionPolicy Bypass -File .\setup_ollama_windows.ps1
$ErrorActionPreference = "Continue"
function Step($m) { Write-Host "`n=== $m ===" -ForegroundColor Cyan }
$warn = @()
$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
$models = @("qwen2.5:7b-instruct-q8_0", "qwen2.5:14b-instruct-q4_K_M")

Step "1. GPU and driver"
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
} else {
    Write-Host "nvidia-smi not found: install the NVIDIA driver first, then rerun." -ForegroundColor Red; exit 1
}

Step "2. Install Ollama (skipped if already installed)"
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    winget install --id Ollama.Ollama -e --accept-source-agreements --accept-package-agreements
    $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [Environment]::GetEnvironmentVariable("Path", "User")
}
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    Write-Host "Ollama still not on PATH: install it from https://ollama.com/download and rerun." -ForegroundColor Red; exit 1
}
ollama --version

Step "3. Environment variables (user level)"
$vars = [ordered]@{ OLLAMA_HOST = "0.0.0.0:11434"; OLLAMA_NUM_PARALLEL = "4"; OLLAMA_KEEP_ALIVE = "24h" }
foreach ($k in $vars.Keys) {
    [Environment]::SetEnvironmentVariable($k, $vars[$k], "User")
    Set-Item -Path "env:$k" -Value $vars[$k]
    Write-Host "  $k = $($vars[$k])"
}

Step "4. Restart Ollama so it picks up the settings"
Get-Process | Where-Object { $_.ProcessName -like "ollama*" } | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 3
$app = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama app.exe"
if (Test-Path $app) { Start-Process $app } else { Start-Process ollama -ArgumentList "serve" -WindowStyle Hidden }
$up = $false
for ($i = 0; $i -lt 30; $i++) {
    try { Invoke-RestMethod http://localhost:11434/api/tags -TimeoutSec 3 | Out-Null; $up = $true; break } catch { Start-Sleep -Seconds 2 }
}
if (-not $up) { Write-Host "Ollama server did not come up on port 11434." -ForegroundColor Red; exit 1 }
Write-Host "  server is up"

Step "5. Download models (~8 GB + ~9 GB)"
foreach ($m in $models) { ollama pull $m }

Step "6. Test each model and check it runs on the GPU"
foreach ($m in $models) {
    Write-Host "  $m :" -NoNewline
    $reply = ollama run $m "Reply with exactly one word: hello"
    Write-Host " $reply"
    $ps = ollama ps | Out-String
    Write-Host $ps
    if ($ps -notmatch "100% GPU") { $warn += "$m is not fully on the GPU (see 'ollama ps' above)" }
    ollama stop $m 2>$null
}

Step "7. Is the server listening on the LAN?"
$listen = netstat -an | Select-String ":11434" | Out-String
Write-Host $listen
if ($listen -notmatch "0\.0\.0\.0:11434") { $warn += "Ollama listens only on localhost: OLLAMA_HOST was not picked up; quit Ollama from the tray and reopen it" }

Step "8. Network profile and firewall (needs Administrator)"
$route = Get-NetRoute -DestinationPrefix "0.0.0.0/0" -ErrorAction SilentlyContinue | Sort-Object RouteMetric | Select-Object -First 1
$ifIndex = $route.InterfaceIndex
if ($isAdmin) {
    $prof = Get-NetConnectionProfile -InterfaceIndex $ifIndex -ErrorAction SilentlyContinue
    if ($prof -and $prof.NetworkCategory -eq "Public") {
        Set-NetConnectionProfile -InterfaceIndex $ifIndex -NetworkCategory Private
        Write-Host "  network '$($prof.Name)' changed from Public to Private"
    } else { Write-Host "  network profile: $($prof.NetworkCategory)" }
    if (-not (Get-NetFirewallRule -DisplayName "Ollama LAN" -ErrorAction SilentlyContinue)) {
        New-NetFirewallRule -DisplayName "Ollama LAN" -Direction Inbound -Protocol TCP -LocalPort 11434 -Action Allow -Profile Private | Out-Null
        Write-Host "  firewall rule 'Ollama LAN' added (TCP 11434, private networks only)"
    } else { Write-Host "  firewall rule 'Ollama LAN' already exists" }
} else {
    $warn += "Not running as Administrator: firewall rule and network profile were NOT set; rerun as Administrator"
}

Step "9. Keep the PC awake on AC power"
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
Write-Host "  sleep and hibernate disabled on AC power"

Step "10. LAN address for the Mac"
$ip = (Get-NetIPAddress -AddressFamily IPv4 -InterfaceIndex $ifIndex -ErrorAction SilentlyContinue |
       Where-Object { $_.IPAddress -notlike "169.254*" } | Select-Object -First 1).IPAddress

Write-Host "`n================ SUMMARY ================" -ForegroundColor Green
Write-Host "Ollama URL for the Mac:  http://${ip}:11434"
Write-Host "Models:                  $($models -join ', ')"
if ($warn.Count) { Write-Host "WARNINGS:" -ForegroundColor Yellow; $warn | ForEach-Object { Write-Host "  - $_" -ForegroundColor Yellow } }
else { Write-Host "No warnings." }
Write-Host "Manual step left: Settings > Windows Update > Pause updates (1 week), so the PC doesn't reboot overnight."
