param(
    [Parameter(Mandatory = $true)][int]$ProcessId,
    # Comma-separated actions: click:X:Y (window-relative), rclick:X:Y, keys:<SendKeys spec>, text:<literal>, wait:MS
    [string]$Actions = '',
    [string]$ActionsFile = ''
)
if ($ActionsFile) { $Actions = (Get-Content -Raw $ActionsFile).Trim() }
# Minimal UI driver for visual QA of the WinInfer IDE window.
Add-Type -AssemblyName System.Windows.Forms
Add-Type @"
using System;
using System.Runtime.InteropServices;
public static class WinUi {
    [StructLayout(LayoutKind.Sequential)] public struct RECT { public int L, T, R, B; }
    [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr h, out RECT r);
    [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
    [DllImport("user32.dll")] public static extern bool SetCursorPos(int x, int y);
    [DllImport("user32.dll")] public static extern void mouse_event(uint f, uint dx, uint dy, uint d, UIntPtr e);
    [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
}
"@
[void][WinUi]::SetProcessDPIAware()
$proc = Get-Process -Id $ProcessId
$h = $proc.MainWindowHandle
[void][WinUi]::SetForegroundWindow($h)
Start-Sleep -Milliseconds 250
$r = New-Object WinUi+RECT
[void][WinUi]::GetWindowRect($h, [ref]$r)
foreach ($a in ($Actions -split ';;')) {
    $parts = $a -split ':', 2
    switch ($parts[0]) {
        'click' {
            $xy = $parts[1] -split ':'
            [void][WinUi]::SetCursorPos($r.L + [int]$xy[0], $r.T + [int]$xy[1])
            Start-Sleep -Milliseconds 80
            [WinUi]::mouse_event(0x02, 0, 0, 0, [UIntPtr]::Zero)
            Start-Sleep -Milliseconds 40
            [WinUi]::mouse_event(0x04, 0, 0, 0, [UIntPtr]::Zero)
        }
        'rclick' {
            $xy = $parts[1] -split ':'
            [void][WinUi]::SetCursorPos($r.L + [int]$xy[0], $r.T + [int]$xy[1])
            Start-Sleep -Milliseconds 80
            [WinUi]::mouse_event(0x08, 0, 0, 0, [UIntPtr]::Zero)
            Start-Sleep -Milliseconds 40
            [WinUi]::mouse_event(0x10, 0, 0, 0, [UIntPtr]::Zero)
        }
        'move' {
            $xy = $parts[1] -split ':'
            [void][WinUi]::SetCursorPos($r.L + [int]$xy[0], $r.T + [int]$xy[1])
        }
        'keys' { [System.Windows.Forms.SendKeys]::SendWait($parts[1]) }
        'text' {
            $escaped = ($parts[1] -replace '([+^%~(){}\[\]])', '{$1}')
            [System.Windows.Forms.SendKeys]::SendWait($escaped)
        }
        'wait' { Start-Sleep -Milliseconds ([int]$parts[1]) }
    }
    Start-Sleep -Milliseconds 150
}
