param(
    [string]$Label = "run",
    [int]$CooldownSec = 10,
    [int]$MaxGpuTempC = 78,
    [string]$OutJson = "D:\WinInfer\artifacts\campaign_014\thermal_sample.json",
    [string[]]$CliArgs
)

function Get-Telemetry {
    $gpu = (nvidia-smi --query-gpu=temperature.gpu,clocks.sm,clocks.mem,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits 2>$null)
    $cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
    $gParts = if ($gpu) { $gpu.Split(',') | ForEach-Object { $_.Trim() } } else { @("NA","NA","NA","NA","NA","NA") }
    return [ordered]@{
        timestamp = (Get-Date -Format "o")
        cpu_clock_mhz = $cpu.CurrentClockSpeed
        cpu_max_clock_mhz = $cpu.MaxClockSpeed
        cpu_load_pct = $cpu.LoadPercentage
        cpu_temp_c = "unavailable_user_mode"
        gpu_temp_c = $gParts[0]
        gpu_sm_mhz = $gParts[1]
        gpu_mem_mhz = $gParts[2]
        gpu_util_pct = $gParts[3]
        gpu_mem_used_mb = $gParts[4]
        gpu_power_w = $gParts[5]
    }
}

Start-Sleep -Seconds $CooldownSec
$before = Get-Telemetry
$t0 = Get-Date
$raw = & D:\WinInfer\build\release\wininfer_cli.exe @CliArgs 2>&1 | Out-String
$t1 = Get-Date
$after = Get-Telemetry

$eligible = $true
$reasons = @()
if ($before.gpu_temp_c -ne "NA" -and [double]$before.gpu_temp_c -gt $MaxGpuTempC) {
    $eligible = $false
    $reasons += "gpu_start_temp_above_${MaxGpuTempC}C"
}
if ($after.cpu_clock_mhz -lt ($before.cpu_clock_mhz * 0.85)) {
    $eligible = $false
    $reasons += "cpu_clock_drop_gt_15pct"
}

$record = [ordered]@{
    label = $Label
    cooldown_sec = $CooldownSec
    elapsed_sec = [math]::Round(($t1 - $t0).TotalSeconds, 3)
    eligible = $eligible
    ineligible_reasons = $reasons
    telemetry_before = $before
    telemetry_after = $after
    raw_output_excerpt = ($raw -split "`r?`n" | Where-Object { $_ -match "Output:|prompt_tokens=|ttft_ms|prefill_tok_s|decode_tok_s|prefill_hc_ms|prefill_deltanet_ms|prefill_moe_ms|prefill_attn_ms|dn_proj_ms|peak_ram_mb" }) -join "`n"
}

$existing = @()
if (Test-Path $OutJson) {
    $parsed = Get-Content -Raw $OutJson | ConvertFrom-Json
    if ($parsed -is [System.Array]) { $existing = $parsed } else { $existing = @($parsed) }
}
$existing += $record
$existing | ConvertTo-Json -Depth 6 | Set-Content -Path $OutJson -Encoding UTF8
Write-Output $record.raw_output_excerpt
Write-Output "[$Label] eligible=$eligible cpu_mhz=$($before.cpu_clock_mhz)->$($after.cpu_clock_mhz) gpu_c=$($before.gpu_temp_c)->$($after.gpu_temp_c)"
