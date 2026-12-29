param(
    [ValidateSet('build','native','test','web','web-4090','open-4090','web-local','train','eval','rl-test')]
    [string]$Task='test'
)
$ErrorActionPreference='Stop'
$env:Path="$HOME\.cargo\bin;"+$env:Path
$python = if ($env:SGS_PYTHON) { $env:SGS_PYTHON } elseif (Test-Path E:\Anaconda\envs\myConda\python.exe) { 'E:\Anaconda\envs\myConda\python.exe' } else { 'python' }
$env:PYO3_PYTHON=(Get-Command $python).Source
$env:PYTHONPATH="$PSScriptRoot\src;$PSScriptRoot\.venv\tools;$PSScriptRoot\..\model-src"
if (!$env:OMP_NUM_THREADS) { $env:OMP_NUM_THREADS='2' }
if ($Task -eq 'train') {
    & $python -m sgs.train @args
    exit $LASTEXITCODE
}
if ($Task -eq 'eval') {
    & $python -m sgs_rl.evaluate @args
    exit $LASTEXITCODE
}
if ($Task -eq 'rl-test') {
    & $python -m unittest discover -s "$PSScriptRoot\..\model-src\tests" -v
    exit $LASTEXITCODE
}
if ($Task -in 'web-4090','open-4090') {
    $env:SGS_LOCAL_MODELS = '0'
    $env:SGS_RL_4090 = '1'
}
if ($Task -eq 'open-4090') {
    & $python "$PSScriptRoot\launch_web.py" @args
    exit $LASTEXITCODE
}
if ($Task -eq 'web-local') {
    $env:SGS_LOCAL_MODELS = '1'
    $env:SGS_RL_4090 = '0'
}
Set-Location $PSScriptRoot
if ($Task -in 'build','native','test') {
    cargo build --locked --release -p sgs-native
    if ($LASTEXITCODE) {exit $LASTEXITCODE}
    # Install only the extension for this Python ABI.
    $suffix = & $python -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))"
    if ($LASTEXITCODE -or !$suffix.EndsWith('.pyd')) { throw "Invalid Python extension suffix: $suffix" }
    $nativeRoot = Join-Path $PSScriptRoot 'src/sgs/win_v4'
    New-Item -ItemType Directory -Path "$nativeRoot/no_muniu" -Force | Out-Null
    Copy-Item -LiteralPath target/release/_native.dll -Destination "$nativeRoot/_native$suffix"
    cargo build --locked --release -p sgs-native -p sgs-engine --features sgs-engine/no-muniu
    if ($LASTEXITCODE) {exit $LASTEXITCODE}
    Copy-Item -LiteralPath target/release/_native.dll -Destination "$nativeRoot/no_muniu/_native$suffix"
    if ($Task -eq 'native') {exit 0}
    if ($Task -eq 'build') {
        Push-Location frontend
        try {
            if (!(Test-Path -LiteralPath node_modules/.bin/vite.cmd)) {
                npm ci --no-audit --no-fund
                if ($LASTEXITCODE) {exit $LASTEXITCODE}
            }
            npm run build
        } finally { Pop-Location }
        exit $LASTEXITCODE
    }
    # The native test executable needs the DLL of PYO3_PYTHON even when
    # another Python installation comes first on the system PATH.
    $testPath = $env:Path
    try {
        $env:Path = (Split-Path -Parent $env:PYO3_PYTHON) + ";" + $testPath
        cargo test --locked --workspace
    } finally {
        $env:Path = $testPath
    }
    if ($LASTEXITCODE) {exit $LASTEXITCODE}
    & $python -m unittest discover -s tests -v
} else {
    & $python -m uvicorn sgs.server:app --host 127.0.0.1 --port 8000
}
exit $LASTEXITCODE
