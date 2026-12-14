# Run from the desktop Basalt directory. Write only aggregate metadata.
$ErrorActionPreference = 'Stop'
$log = Get-Content startup.log
$crashes = @($log | Select-String 'unhandled SEH exception')
$pressure = foreach ($size in 64,70,96) {
    $label = "win11_cache_pressure_${size}g"
    $result = Get-Content "probe-results/$label/result.json" -Raw | ConvertFrom-Json
    $tokens = $result.fill | ForEach-Object { $_.usage.prompt_tokens } | Measure-Object -Average -Minimum -Maximum
    [ordered]@{label=$label; prompts=$tokens; recall=$result.recall.Count}
}
[ordered]@{
    cpu=(Get-CimInstance Win32_Processor).Name
    model='Qwen4-35B-A3B'
    source='D:\basalt\startup.log'
    lines=$log.Count
    done=@($log | Select-String ' done  pp=').Count
    errors=@($log | Select-String 'end=error').Count
    crashes=@($crashes | ForEach-Object { $_.Line })
    pressure=$pressure
} | ConvertTo-Json -Depth 5
