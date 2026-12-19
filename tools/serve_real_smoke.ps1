# Part 1a: Real-engine NDJSON smoke script for `wininfer_cli serve`
param(
    [string]$Cli = 'D:\WinInfer\build\release\wininfer_cli.exe',
    [string]$ModelDir = 'D:\WinInfer\models\qwen4-35b-a3b\verified'
)

$ErrorActionPreference = 'Continue'
$s1 = Join-Path $ModelDir 'Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf'
$s2 = Join-Path $ModelDir 'Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf'
$s3 = Join-Path $ModelDir 'Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf'
$mtp = Join-Path $ModelDir 'mtp-Qwen4-35B-A3B-Q4_0.gguf'

$psi = New-Object System.Diagnostics.ProcessStartInfo
$psi.FileName = $Cli
$psi.Arguments = "serve --model `"$s1`" --model `"$s2`" --model `"$s3`" --mtp `"$mtp`" --mtp-drafts 2 --threads 6 --max-seq 4096"
$psi.UseShellExecute = $false
$psi.RedirectStandardInput = $true
$psi.RedirectStandardOutput = $true
$psi.RedirectStandardError = $false

$sw = [System.Diagnostics.Stopwatch]::StartNew()
$proc = [System.Diagnostics.Process]::Start($psi)

try {
    $ready = $proc.StandardOutput.ReadLine()
    $loadMs = $sw.ElapsedMilliseconds
    Write-Host "LOAD_MS=$loadMs READY=$ready"

    $proc.StandardInput.WriteLine('{"op":"generate","id":"r1","session":"real","prompt":"What is 2 + 2? Answer concisely.","max_tokens":16,"temperature":0.0}')
    $proc.StandardInput.Flush()
    while ($true) {
        $line = $proc.StandardOutput.ReadLine()
        if ($null -eq $line) { break }
        if ($line -match '"event":"(started|done|error)"') {
            Write-Host "R1: $line"
        }
        if ($line -match '"event":"(done|error)"') { break }
    }

    $proc.StandardInput.WriteLine('{"op":"stats"}')
    $proc.StandardInput.Flush()
    Write-Host "STATS: $($proc.StandardOutput.ReadLine())"

    $proc.StandardInput.WriteLine('{"op":"shutdown"}')
    $proc.StandardInput.Flush()
    Write-Host "SHUTDOWN: $($proc.StandardOutput.ReadLine())"
    $proc.WaitForExit(10000) | Out-Null
} finally {
    if ($proc -and !$proc.HasExited) { $proc.Kill() }
}
