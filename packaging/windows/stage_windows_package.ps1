param(
    [Parameter(Mandatory = $true)][string]$Version,
    [Parameter(Mandatory = $true)][string]$BuildDir,
    [Parameter(Mandatory = $true)][string]$OutDir,
    [string]$PythonVersion = "3.11.9"
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$BuildDir = (Resolve-Path $BuildDir).Path
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$OutDir = (Resolve-Path $OutDir).Path

$WorkDir = Join-Path ([System.IO.Path]::GetTempPath()) ("strata-win-pkg-" + [System.Guid]::NewGuid().ToString("N"))
$StageName = "Strata-DeepSeek-V4.1-Flash-$Version-win64"
$Stage = Join-Path $WorkDir $StageName

try {
    New-Item -ItemType Directory -Force -Path `
        "$Stage\bin", "$Stage\serve", "$Stage\tools\deepseek41", "$Stage\data", `
        "$Stage\examples", "$Stage\docs\assets\readme", "$Stage\packaging\windows", "$Stage\python" | Out-Null

    Write-Host "[Package] Staging Windows CUDA executables from $BuildDir..."
    foreach ($exe in @("strata-deepseek41-experimental.exe", "strata-deepseek41.exe", "strata-deepseek41-inspect.exe")) {
        $candidates = @(
            (Join-Path $BuildDir $exe),
            (Join-Path $BuildDir "Release\$exe")
        )
        $src = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
        if (-not $src) {
            throw "Missing executable $exe in $BuildDir"
        }
        Copy-Item $src (Join-Path "$Stage\bin" $exe) -Force
    }

    Write-Host "[Package] Bundling CUDA runtime DLLs..."
    $CudaBin = if ($env:CUDA_PATH) { Join-Path $env:CUDA_PATH "bin" } else { "" }
    if (-not (Test-Path $CudaBin)) {
        $nvcc = Get-Command nvcc -ErrorAction Stop
        $CudaBin = Split-Path $nvcc.Source -Parent
    }
    foreach ($pattern in @("cudart64_*.dll", "cublas64_*.dll", "cublasLt64_*.dll")) {
        $dlls = Get-ChildItem -Path $CudaBin -Filter $pattern -File
        if (-not $dlls) {
            # CUDA 13.x also places some DLLs under bin\x64 on Windows
            $x64Bin = Join-Path $CudaBin "x64"
            if (Test-Path $x64Bin) {
                $dlls = Get-ChildItem -Path $x64Bin -Filter $pattern -File
            }
        }
        if (-not $dlls) {
            throw "Missing CUDA runtime DLL matching $pattern under $CudaBin"
        }
        foreach ($dll in $dlls) {
            Copy-Item $dll.FullName (Join-Path "$Stage\bin" $dll.Name) -Force
        }
    }

    Write-Host "[Package] Downloading embedded Python $PythonVersion (amd64)..."
    $PyZip = Join-Path $WorkDir "python-$PythonVersion-embed-amd64.zip"
    Invoke-WebRequest -Uri "https://www.python.org/ftp/python/$PythonVersion/python-$PythonVersion-embed-amd64.zip" -OutFile $PyZip
    Expand-Archive -Path $PyZip -DestinationPath "$Stage\python" -Force

    # Enable site-packages & app root on sys.path in the embeddable Python ._pth file
    $PthFile = Get-ChildItem "$Stage\python" -Filter "python*._pth" | Select-Object -First 1
    if (-not $PthFile) { throw "Missing python*._pth in embeddable Python" }
    $pthLines = Get-Content $PthFile.FullName
    $pthLines = $pthLines -replace '^#\s*import site$', 'import site'
    $pthLines += ".."
    Set-Content -Path $PthFile.FullName -Value $pthLines -Encoding ASCII

    Write-Host "[Package] Installing pip and Python runtime dependencies into embedded Python..."
    $GetPip = Join-Path $WorkDir "get-pip.py"
    Invoke-WebRequest -Uri "https://bootstrap.pypa.io/get-pip.py" -OutFile $GetPip
    & "$Stage\python\python.exe" $GetPip --no-warn-script-location
    if ($LASTEXITCODE -ne 0) { throw "get-pip.py failed" }
    & "$Stage\python\python.exe" -m pip install --no-cache-dir --no-warn-script-location -r (Join-Path $RepoRoot "requirements.txt")
    if ($LASTEXITCODE -ne 0) { throw "pip install requirements.txt failed" }
    & "$Stage\python\python.exe" -c "import numpy,jinja2,regex,PIL,requests,psutil; print('Embedded Python deps OK')"
    if ($LASTEXITCODE -ne 0) { throw "Embedded Python dependency verification failed" }

    Write-Host "[Package] Staging Strata frontend, web UI, manifests, and launcher..."
    Get-ChildItem (Join-Path $RepoRoot "serve") -File | Where-Object {
        ($_.Extension -eq ".py" -or $_.Name -in @("chat_template.jinja", "deepseek41_LICENSE")) -and
        $_.Name -notlike "test_*.py" -and $_.Name -ne "mcp_fake_server.py"
    } | ForEach-Object { Copy-Item $_.FullName (Join-Path "$Stage\serve" $_.Name) -Force }
    Copy-Item (Join-Path $RepoRoot "serve\web") "$Stage\serve\web" -Recurse -Force

    foreach ($f in @("strata_tokenizer.py", "gguf_reader.py", "_paths.py")) {
        $p = Join-Path $RepoRoot "tools\$f"
        if (Test-Path $p) { Copy-Item $p (Join-Path "$Stage\tools" $f) -Force }
    }
    foreach ($f in @("launcher.py", "launcher_web.py", "serve_experimental.py", "download_assets.py", "startup_assets.py", "hash_proof.py", "verify_inputs.py")) {
        Copy-Item (Join-Path $RepoRoot "tools\deepseek41\$f") (Join-Path "$Stage\tools\deepseek41" $f) -Force
    }

    Copy-Item (Join-Path $RepoRoot "data\*") "$Stage\data" -Recurse -Force
    Copy-Item (Join-Path $RepoRoot "examples\*") "$Stage\examples" -Recurse -Force
    Copy-Item (Join-Path $RepoRoot "requirements.txt") "$Stage\requirements.txt" -Force
    Copy-Item (Join-Path $RepoRoot "LICENSE") "$Stage\LICENSE" -Force
    if (Test-Path (Join-Path $RepoRoot "docs\THIRD_PARTY.md")) {
        Copy-Item (Join-Path $RepoRoot "docs\THIRD_PARTY.md") "$Stage\docs\THIRD_PARTY.md" -Force
    }
    Copy-Item (Join-Path $RepoRoot "packaging\windows\Strata-GUI.bat") "$Stage\Strata-GUI.bat" -Force
    Copy-Item (Join-Path $RepoRoot "packaging\windows\launch_gui.py") "$Stage\packaging\windows\launch_gui.py" -Force

    # Generate Windows .ico from whale-girl.png using bundled Pillow
    $PngIcon = Join-Path $RepoRoot "docs\assets\readme\whale-girl.png"
    if (Test-Path $PngIcon) {
        Copy-Item $PngIcon "$Stage\docs\assets\readme\whale-girl.png" -Force
        & "$Stage\python\python.exe" -c "from PIL import Image; img = Image.open(r'$PngIcon').convert('RGBA'); img.save(r'$Stage\strata.ico', format='ICO', sizes=[(256,256),(128,128),(64,64),(48,48),(32,32),(16,16)])"
        if ($LASTEXITCODE -ne 0) { throw "Failed to generate strata.ico" }
    }

    # Clean __pycache__ before archiving
    Get-ChildItem $Stage -Directory -Recurse -Filter "__pycache__" | Remove-Item -Recurse -Force

    Write-Host "[Package] Building Windows portable .zip..."
    $ZipOut = Join-Path $OutDir "$StageName-portable.zip"
    if (Test-Path $ZipOut) { Remove-Item $ZipOut -Force }
    if (Get-Command 7z -ErrorAction SilentlyContinue) {
        & 7z a -tzip -mx=5 $ZipOut $Stage | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "7z failed" }
    } else {
        Compress-Archive -Path $Stage -DestinationPath $ZipOut -CompressionLevel Optimal
    }

    Write-Host "[Package] Building Windows one-click Inno Setup installer (.exe)..."
    $Iscc = Get-Command iscc -ErrorAction SilentlyContinue
    if (-not $Iscc) {
        $defaultIscc = "C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
        if (Test-Path $defaultIscc) { $Iscc = Get-Item $defaultIscc }
    }
    if (-not $Iscc) { throw "Inno Setup (ISCC.exe) not found" }
    $IssScript = Join-Path $RepoRoot "packaging\windows\strata-deepseek41.iss"
    & $Iscc.FullName `
        "/DAppVersion=$Version" `
        "/DStageDir=$Stage" `
        "/DOutputDir=$OutDir" `
        "/DOutputBaseFilename=Strata-DeepSeek-V4.1-Flash-$Version-win64-setup" `
        $IssScript
    if ($LASTEXITCODE -ne 0) { throw "ISCC failed" }

    Write-Host "[Package] Windows packages created:"
    Get-ChildItem $OutDir | Format-Table Name, @{N='SizeMB';E={[math]::Round($_.Length/1MB,1)}}
} finally {
    if (Test-Path $WorkDir) {
        Remove-Item $WorkDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
