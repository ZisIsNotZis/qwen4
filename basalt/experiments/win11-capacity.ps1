param(
    [int]$Slots = 8,
    [int]$Context = 65536,
    [ValidateSet('int8','q4_0','nvfp4')][string]$KV = 'int8',
    [string]$Desktop = [Environment]::GetFolderPath('Desktop'),
    [int]$TimeoutSeconds = 180
)
$ErrorActionPreference = 'Stop'
$root = Join-Path $Desktop 'basalt'
$engine = Join-Path $root 'bin\basalt.exe'
$model = Join-Path $Desktop 'qwen4_35b_a3b'
$label = "win11_s${Slots}_ctx${Context}_${KV}"
$out = Join-Path $root "probe-results\$label"
New-Item -ItemType Directory -Path $out -Force | Out-Null
'QUIT' | Set-Content "$out\stdin.txt" -Encoding Ascii
$flags = @('--serve','--max-running',"$Slots",'--max-context',"$Context",'--kv',$KV,
    '--prefill','8192','--checkpoint-pool-mib','1024','--spec','8','--drafter','dflash2')
$started = Get-Date
$p = Start-Process $engine -ArgumentList (@('--model',('"{0}"' -f $model)) + $flags) `
    -WorkingDirectory $root -NoNewWindow -PassThru -RedirectStandardInput "$out\stdin.txt" `
    -RedirectStandardOutput "$out\stdout.log" -RedirectStandardError "$out\stderr.log"
$null = $p.Handle
$timedOut = -not $p.WaitForExit($TimeoutSeconds * 1000)
if ($timedOut) { $p.Kill(); $p.WaitForExit() }
$exitCode = $p.ExitCode
$lines = @(Get-Content "$out\stdout.log")
$ceiling = $lines | Select-String '^INFO elastic_kv_ceiling=(\d+)' | Select-Object -Last 1
$result = [ordered]@{
    label = $label; model = $model; model_bytes = (Get-Item $model).Length; flags = $flags
    scenario = 'startup only'; cache_n = $null; exit_code = $exitCode; timed_out = $timedOut
    elapsed_seconds = ((Get-Date) - $started).TotalSeconds
    ready = [bool]($lines -match '^READY\b')
    elastic_kv_ceiling = $(if ($ceiling) { [long]$ceiling.Matches[0].Groups[1].Value } else { $null })
    startup_info = @($lines -match '^(INFO|READY)\b' | Select-Object -First 25 | ForEach-Object { [string]$_ })
    stderr_tail = @(Get-Content "$out\stderr.log" -Tail 16 | ForEach-Object { [string]$_ })
}
$json = $result | ConvertTo-Json -Depth 4 -Compress
$json | Set-Content "$out\result.json" -Encoding UTF8
$json
