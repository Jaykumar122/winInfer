$ErrorActionPreference = 'Stop'
$env:CARGO_TARGET_DIR = 'D:\WinInfer\editor\target'
$env:PATH = "C:\Users\singh\.cargo\bin;$env:PATH"
Set-Location 'D:\WinInfer\editor'

Write-Host '=== cargo test --workspace ==='
cargo test --workspace
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host '=== cargo clippy --workspace --all-targets -- -D warnings ==='
cargo clippy --workspace --all-targets -- -D warnings
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host '=== All checks passed ==='
