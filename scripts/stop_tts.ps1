<#
.SYNOPSIS
    Safely stop ONLY processes started by the kannadavoice project.
.DESCRIPTION
    Matches processes whose CommandLine explicitly references
    F:\AI\Projects\Srujan\kannadavoice so unrelated production Python/ComfyUI
    processes are never touched.
#>

$ProjectMarker = "F:\AI\Projects\Srujan\kannadavoice"
Write-Host "Checking for processes belonging to: $ProjectMarker"

try {
    $procs = Get-CimInstance Win32_Process -ErrorAction Stop | Where-Object {
        $_.CommandLine -and ($_.CommandLine -like "*$ProjectMarker*") -and ($_.ProcessId -ne $PID)
    }
} catch {
    Write-Warning "CIM query unavailable; falling back to Get-Process path check."
    $procs = Get-Process | Where-Object {
        $_.Path -and ($_.Path -like "$ProjectMarker*") -and ($_.Id -ne $PID)
    }
}

if (-not $procs) {
    Write-Host "No running kannadavoice project processes found."
} else {
    foreach ($p in $procs) {
        $procId = if ($p.ProcessId) { $p.ProcessId } else { $p.Id }
        $procName = if ($p.Name) { $p.Name } else { $p.ProcessName }
        Write-Host "Stopping project process PID=$procId ($procName)..."
        Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue
    }
    Start-Sleep -Seconds 2
}

Write-Host "`nGPU status after shutdown check:"
nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv
