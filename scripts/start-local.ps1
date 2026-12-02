#Requires -Version 5.1
# Starts Atlas AI locally. Ctrl+C stops only the process roots started here.
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$BackendDir = Join-Path $ProjectRoot 'backend'
$FrontendDir = Join-Path $ProjectRoot 'frontend'
$PythonExe = Join-Path $BackendDir '.venv\Scripts\python.exe'
$BackendUrl = 'http://127.0.0.1:8000'
$FrontendUrl = 'http://127.0.0.1:5173'
$DefaultOllamaUrl = 'http://localhost:11434'
$OllamaUrl = [Environment]::GetEnvironmentVariable('ATLAS_OLLAMA_BASE_URL', 'Process')
if ($null -eq $OllamaUrl) { $OllamaUrl = $DefaultOllamaUrl }
$OllamaUrl = $OllamaUrl.TrimEnd('/')
$CmdExe = [Environment]::GetEnvironmentVariable('ComSpec', 'Process')
if ([string]::IsNullOrWhiteSpace($CmdExe)) { $CmdExe = 'cmd.exe' }
$Taskkill = Join-Path ([Environment]::GetEnvironmentVariable('SystemRoot', 'Process')) 'System32\taskkill.exe'
$Tracked = [System.Collections.ArrayList]::new()
function Test-PortInUse([int]$Port) {
    $listeners = [System.Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners()
    return (@($listeners | Where-Object { $_.Port -eq $Port }).Count -gt 0)
}
function Get-Http([string]$Url) {
    try {
        return (Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 3 -MaximumRedirection 0).Content
    } catch {
        if ($_.Exception -is [System.Management.Automation.PipelineStoppedException]) { throw }
        return $null
    }
}
function Get-Json([string]$Url) {
    $text = Get-Http $Url
    if ($null -eq $text) { return $null }
    try { return ($text | ConvertFrom-Json) } catch { return $null }
}
function Test-OpenApi([string]$Url) {
    $doc = Get-Json $Url
    if ($null -eq $doc) { return $false }
    $info = $doc.PSObject.Properties['info']
    if ($null -eq $info -or $null -eq $info.Value) { return $false }
    $title = $info.Value.PSObject.Properties['title']
    return ($null -ne $title -and $title.Value -eq 'Atlas AI API')
}
function Get-OllamaTags {
    $doc = Get-Json "$OllamaUrl/api/tags"
    if ($null -eq $doc) { return $null }
    $models = $doc.PSObject.Properties['models']
    if ($null -eq $models -or ($null -ne $models.Value -and $models.Value -isnot [System.Array])) { return $null }
    $names = @()
    foreach ($model in @($models.Value)) {
        if ($null -eq $model) { continue }
        if ($model -isnot [System.Management.Automation.PSCustomObject]) { return $null }
        $nameProp = $model.PSObject.Properties['name']
        if ($null -eq $nameProp -or $nameProp.Value -isnot [string] -or [string]::IsNullOrWhiteSpace($nameProp.Value)) { return $null }
        $names += $nameProp.Value
    }
    return [pscustomobject]@{ Names = $names }
}
function Wait-Service {
    param([string]$Name, [System.Diagnostics.Process]$Process, [scriptblock]$Probe, [int]$TimeoutSeconds)
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        $Process.Refresh()
        if ($Process.HasExited) { throw "$Name exited with code $($Process.ExitCode). See frontend/README.md for manual startup." }
        if (& $Probe) { return }
        Start-Sleep -Milliseconds 500
    }
    throw "$Name did not become ready within $TimeoutSeconds seconds. See frontend/README.md for manual startup."
}
function Start-ServiceProcess {
    param([string]$Name, [string]$FilePath, [string[]]$Arguments, [string]$WorkingDirectory)
    try {
        $process = Start-Process -FilePath $FilePath -ArgumentList $Arguments -WorkingDirectory $WorkingDirectory -WindowStyle Minimized -PassThru
    } catch {
        if ($_.Exception -is [System.Management.Automation.PipelineStoppedException]) { throw }
        throw "Failed to start ${Name}: $($_.Exception.Message). See frontend/README.md for manual startup."
    }
    [void]$Tracked.Add([pscustomobject]@{ Name = $Name; Process = $process })
    return $process
}
function Stop-Tree($Process) {
    try {
        if ($null -eq $Process) { return }
        $Process.Refresh()
        if ($Process.HasExited) { return }
        $info = [System.Diagnostics.ProcessStartInfo]::new($Taskkill, "/PID $($Process.Id) /T /F")
        $info.UseShellExecute = $false; $info.CreateNoWindow = $true
        $info.RedirectStandardOutput = $true; $info.RedirectStandardError = $true
        $killer = [System.Diagnostics.Process]::Start($info)
        [void]$killer.WaitForExit(5000)
        $killer.Dispose()
        $Process.Refresh()
        if (-not $Process.HasExited) { $Process.Kill() }
    } catch { }
}
$exitCode = 0
try {
    if ([string]::IsNullOrWhiteSpace($OllamaUrl)) { throw 'ATLAS_OLLAMA_BASE_URL is blank. Unset it or set a URL.' }
    $RequiredModels = @('qwen3-embedding:0.6b', 'qwen3:1.7b')
    foreach ($setting in @('ATLAS_EMBEDDING_MODEL', 'ATLAS_ANSWER_MODEL')) {
        $model = [Environment]::GetEnvironmentVariable($setting, 'Process')
        if ($null -eq $model) { continue }
        if ([string]::IsNullOrWhiteSpace($model)) { throw "$setting is blank. Unset it or set a model tag." }
        if (-not ($RequiredModels -ccontains $model)) { $RequiredModels += $model }
    }
    if (-not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) { throw 'Backend venv python not found. See frontend/README.md for setup.' }
    $pythonVersion = (& $PythonExe --version 2>&1 | Out-String).Trim()
    if ($pythonVersion -notmatch '^Python 3\.14\.') { throw "Backend venv must use Python 3.14 (found '$pythonVersion'). See frontend/README.md for setup." }
    $node = Get-Command node.exe -ErrorAction SilentlyContinue
    $npm = Get-Command npm.cmd -ErrorAction SilentlyContinue
    if (-not $node -or -not $npm) { throw 'node.exe or npm.cmd not found. See frontend/README.md for setup.' }
    $nodeVersion = (& $node.Source --version 2>&1 | Out-String).Trim()
    if (-not ($nodeVersion -match '^v(\d+)\.') -or [int]$Matches[1] -lt 24) { throw "Node.js 24 or newer is required (found '$nodeVersion'). See frontend/README.md for setup." }
    if (-not (Test-Path -LiteralPath (Join-Path $FrontendDir 'node_modules\.bin\vite.cmd'))) { throw 'Frontend dependencies are missing. See frontend/README.md for setup.' }
    foreach ($port in 8000, 5173) { if (Test-PortInUse $port) { throw "Port $port is already in use; the launcher will not stop or reuse it." } }
    $ollamaProbe = {
        $tags = Get-OllamaTags
        if ($null -eq $tags) { return $false }
        $missing = @($RequiredModels | Where-Object { $tags.Names -cnotcontains $_ })
        if ($missing.Count -gt 0) { throw "Ollama is missing model tag(s): $($missing -join ', '). Pull them manually; the launcher never pulls models." }
        return $true
    }
    if (& $ollamaProbe) {
        $ollamaStatus = 'reused (left running)'
    } else {
        if ($OllamaUrl -notin @('http://localhost:11434', 'http://127.0.0.1:11434')) { throw 'Configured Ollama endpoint is not reachable and is not the standard local address. Start it manually; see frontend/README.md.' }
        $ollamaHost = [Environment]::GetEnvironmentVariable('OLLAMA_HOST', 'Process')
        if ($ollamaHost -and @('127.0.0.1:11434', 'localhost:11434') -notcontains $ollamaHost) { throw 'OLLAMA_HOST is non-standard. Start Ollama manually; see frontend/README.md.' }
        if (Test-PortInUse 11434) { throw 'Port 11434 is in use but not answering as Ollama. Start it manually; see frontend/README.md.' }
        $ollama = Get-Command ollama.exe -ErrorAction SilentlyContinue
        if (-not $ollama) { throw 'Ollama is not running and ollama.exe was not found. Start it manually; see frontend/README.md.' }
        Write-Host 'Starting ollama serve...'
        $ollamaProcess = Start-ServiceProcess 'Ollama' $ollama.Source @('serve') $ProjectRoot
        Wait-Service 'Ollama' $ollamaProcess $ollamaProbe 30
        $ollamaStatus = 'started'
    }
    $backendProbe = { return (Test-OpenApi "$BackendUrl/openapi.json") }
    $frontendProbe = {
        if (-not (Test-OpenApi "$FrontendUrl/api/openapi.json")) { return $false }
        $html = Get-Http "$FrontendUrl/"
        return ($null -ne $html -and $html -match 'id="root"')
    }
    Write-Host "Starting backend at $BackendUrl..."
    $backendProcess = Start-ServiceProcess 'Backend' $PythonExe @('-m', 'uvicorn', 'main:app', '--host', '127.0.0.1', '--port', '8000') $BackendDir
    Wait-Service 'Backend' $backendProcess $backendProbe 90
    Write-Host "Starting Vite at $FrontendUrl..."
    $previousTarget = [Environment]::GetEnvironmentVariable('ATLAS_API_TARGET', 'Process')
    [Environment]::SetEnvironmentVariable('ATLAS_API_TARGET', $BackendUrl, 'Process')
    try {
        $frontendProcess = Start-ServiceProcess 'Vite' $CmdExe @('/d', '/s', '/c', 'npm.cmd run dev -- --host 127.0.0.1 --port 5173 --strictPort') $FrontendDir
    } finally {
        [Environment]::SetEnvironmentVariable('ATLAS_API_TARGET', $previousTarget, 'Process')
    }
    Wait-Service 'Vite' $frontendProcess $frontendProbe 60
    Write-Host ''
    Write-Host 'Atlas AI is ready.' -ForegroundColor Green
    Write-Host "  App: $FrontendUrl/  API: $BackendUrl/openapi.json  Proxy: $FrontendUrl/api/openapi.json"
    Write-Host "  Ollama: $ollamaStatus"
    Write-Host ''
    Write-Host 'Press Ctrl+C to stop the processes started by this launcher.'

    while ($true) {
        foreach ($entry in $Tracked) {
            $entry.Process.Refresh()
            if ($entry.Process.HasExited) { throw "$($entry.Name) exited unexpectedly with code $($entry.Process.ExitCode)." }
        }
        Start-Sleep -Seconds 1
    }
} catch {
    if ($_.Exception -isnot [System.Management.Automation.PipelineStoppedException]) {
        $exitCode = 1
        Write-Host "ERROR: $($_.Exception.Message)" -ForegroundColor Red
    }
} finally {
    for ($index = $Tracked.Count - 1; $index -ge 0; $index--) { Stop-Tree $Tracked[$index].Process }
}
exit $exitCode
