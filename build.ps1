# Build script for fooocus_rust
$projectName = "."
$targetDir = "target"
$exeName = "fooocusr.exe" # Assuming Windows based on .ps1 request, but can be adjusted

Write-Host "--- Starting build process for $projectName ---" -ForegroundColor Cyan

# 1. Check if Rust toolchain is installed
if (!(Get-Command cargo -ErrorAction SilentlyContinue)) {
    Write-Error "Error: Rust toolchain is not installed or 'cargo' is not in the PATH."
    Write-Host "Please install Rust from https://rustup.rs/" -ForegroundColor Yellow
    exit 1
}

Write-Host "[1/3] Toolchain check passed." -ForegroundColor Green

# 2. Ensure target directory exists
if (!(Test-Path $targetDir)) {
    Write-Host "[2/3] Creating $targetDir directory..." -ForegroundColor Gray
    New-Item -ItemType Directory -Path $targetDir | Out-Null
} else {
    Write-Host "[2/3] $targetDir directory already exists." -ForegroundColor Gray
}

# 3. Run cargo build --release
Write-Host "[3/3] Running 'cargo build --release'..." -ForegroundColor Cyan
cargo build --release

# Check if the build succeeded
if ($LASTEXITCODE -eq 0) {
    Write-Host "`n--- Build Successful! ---" -ForegroundColor Green
    
    # 4. Provide final location (handling different possible output paths)
    $buildPath = Join-Path $targetDir "release"
    if (Test-Path $buildPath) {
        $exePath = Join-Path $buildPath $exeName
        if (Test-Path $exePath) {
            Write-Host "Executable location: $(Resolve-Path $exePath)" -ForegroundColor White
        } else {
            Write-Host "Build completed, but could not locate $exeName in $buildPath" -ForegroundColor Yellow
        }
    }
} else {
    # 5. Handle errors gracefully
    Write-Host "`n--- Build Failed! ---" -ForegroundColor Red
    Write-Host "Please check the compiler output above for details." -ForegroundColor Yellow
    exit 1
}
