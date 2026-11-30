param(
    [string]$PythonExe = "python",
    [ValidateSet("smoke10", "dev", "test")]
    [string]$Split = "test",
    [string]$RunSuffix = "formal-v2"
)

$ErrorActionPreference = "Continue"
$projectRoot = Split-Path -Parent $PSScriptRoot
$runsRoot = Join-Path $projectRoot "runs"
$statusFile = Join-Path $runsRoot ("xunfei-{0}-{1}-queue-status.log" -f $Split, $RunSuffix)
$lockFile = Join-Path $runsRoot ("xunfei-{0}-{1}-queue.lock" -f $Split, $RunSuffix)
$filterArtifact = Join-Path $projectRoot ("data\local\official_datafilter\{0}\filter_result.jsonl" -f $Split)

function Write-QueueStatus([string]$message) {
    $line = "{0} {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $message
    Add-Content -LiteralPath $statusFile -Value $line -Encoding UTF8
}

if (-not $env:XUNFEI_API_KEY) {
    Write-QueueStatus "ERROR XUNFEI_API_KEY is not set"
    exit 2
}
if (-not (Test-Path -LiteralPath $filterArtifact)) {
    Write-QueueStatus "ERROR missing_filter_artifact=$filterArtifact"
    exit 3
}

# Hold an exclusive handle for the lifetime of the queue.  This prevents two
# invocations from calling the API and writing the same run directory at once.
try {
    $queueLock = [System.IO.File]::Open($lockFile, [System.IO.FileMode]::OpenOrCreate,
        [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None)
}
catch {
    Write-QueueStatus "ERROR queue_already_running lock=$lockFile"
    exit 4
}

$experiments = @(
    @{ Id = "E0"; Calls = 900;  Filter = $false; Reranker = $false },
    @{ Id = "E1"; Calls = 900;  Filter = $false; Reranker = $false },
    @{ Id = "E2"; Calls = 900;  Filter = $true;  Reranker = $false },
    @{ Id = "E3"; Calls = 1400; Filter = $true;  Reranker = $false },
    @{ Id = "E4"; Calls = 1400; Filter = $true;  Reranker = $false },
    @{ Id = "E5"; Calls = 1400; Filter = $true;  Reranker = $true  },
    @{ Id = "E6"; Calls = 2200; Filter = $true;  Reranker = $true  },
    @{ Id = "E7"; Calls = 2400; Filter = $true;  Reranker = $true  }
)

Set-Content -LiteralPath $statusFile -Value "" -Encoding UTF8
Write-QueueStatus "QUEUE_STARTED split=$Split protocol=unified-agent-contract-v2"
$evaluationDirs = @()
$filterAnalysis = Join-Path $runsRoot ("official-datafilter-{0}-{1}-analysis.json" -f $Split, $RunSuffix)
if (-not (Test-Path -LiteralPath $filterAnalysis)) {
    Push-Location $projectRoot
    try {
        & $PythonExe -B -m evaluation.filter_analysis --dataset (Join-Path $projectRoot "data\local\formal500_v1\dataset.jsonl") --filters $filterArtifact --split $Split --output $filterAnalysis
        $filterExit = $LASTEXITCODE
    }
    finally {
        Pop-Location
    }
    Write-QueueStatus "FILTER_ANALYSIS_FINISHED exit_code=$filterExit output=$filterAnalysis"
}

foreach ($item in $experiments) {
    $id = $item.Id
    $runId = "xunfei-{0}-4b-{1}-{2}" -f $id.ToLowerInvariant(), $Split, $RunSuffix
    $outputDir = Join-Path $runsRoot $runId
    $manifest = Join-Path $outputDir "run_manifest.json"
    $evaluationDir = Join-Path $runsRoot ("{0}-evaluation" -f $runId)
    $evaluationSummary = Join-Path $evaluationDir "experiment_summary.json"
    $log = Join-Path $runsRoot ("{0}.log" -f $runId)

    $manifestStatus = $null
    if (Test-Path -LiteralPath $manifest) {
        try { $manifestStatus = (Get-Content -LiteralPath $manifest -Raw -Encoding UTF8 | ConvertFrom-Json).status } catch { $manifestStatus = "invalid" }
    }
    if ($manifestStatus -ne "complete") {
        $arguments = @(
            "-B", "-m", "integration.runner",
            "--experiment", $id,
            "--split", $Split,
            "--run-id", $runId,
            "--output-dir", $outputDir,
            "--provider", "xunfei",
            "--model", "spark-x2.6-4b",
            "--base-url", "https://maas-api.cn-huabei-1.xf-yun.com/v2/chat/completions",
            "--api-key-env", "XUNFEI_API_KEY",
            "--max-calls", [string]$item.Calls,
            "--timeout", "120",
            "--retries", "5",
            "--reranker-retries", "5",
            "--allow-api",
            "--overwrite"
        )
        if ($manifestStatus -eq "partial") {
            $arguments += "--resume"
            Write-QueueStatus "$id RESUMING_FAILED_SAMPLES run_id=$runId"
        }
        if ($item.Filter) {
            $arguments += @("--filter-artifact", $filterArtifact)
        }
        if ($item.Reranker) {
            $arguments += @(
                "--reranker-provider", "xunfei",
                "--reranker-model", "xop3qwen8breranker",
                "--reranker-base-url", "https://maas-api.cn-huabei-1.xf-yun.com/v2/rerank",
                "--reranker-api-key-env", "XUNFEI_API_KEY"
            )
        }

        Write-QueueStatus "$id STARTED run_id=$runId"
        Push-Location $projectRoot
        try {
            & $PythonExe @arguments 2>&1 | Tee-Object -LiteralPath $log
            $exitCode = $LASTEXITCODE
        }
        finally {
            Pop-Location
        }
        Write-QueueStatus "$id GENERATION_FINISHED exit_code=$exitCode manifest=$([bool](Test-Path -LiteralPath $manifest))"
    }
    else {
        Write-QueueStatus "$id GENERATION_SKIPPED manifest_complete"
    }

    if (Test-Path -LiteralPath $manifest) {
        Write-QueueStatus "$id EVALUATION_STARTED"
        Push-Location $projectRoot
        try {
            & $PythonExe -B -m evaluation.workflow run --run-dir $outputDir --output-dir $evaluationDir --overwrite 2>&1 |
                Tee-Object -LiteralPath (Join-Path $runsRoot ("{0}-evaluation.log" -f $runId))
            $evalExit = $LASTEXITCODE
        }
        finally {
            Pop-Location
        }
        Write-QueueStatus "$id EVALUATION_FINISHED exit_code=$evalExit summary=$([bool](Test-Path -LiteralPath $evaluationSummary))"
    }
    if (Test-Path -LiteralPath $evaluationSummary) {
        $evaluationDirs += $evaluationDir
    }
}

$comparison = Join-Path $runsRoot ("xunfei-4b-{0}-{1}-comparison.csv" -f $Split, $RunSuffix)
if ($evaluationDirs.Count -eq $experiments.Count) {
    Push-Location $projectRoot
    try {
        & $PythonExe -B -m evaluation.workflow compare --evaluations $evaluationDirs --output $comparison --overwrite 2>&1 |
            Tee-Object -LiteralPath (Join-Path $runsRoot ("xunfei-4b-{0}-{1}-comparison.log" -f $Split, $RunSuffix))
        $compareExit = $LASTEXITCODE
    }
    finally {
        Pop-Location
    }
    Write-QueueStatus "COMPARISON_FINISHED exit_code=$compareExit output=$comparison"
    $bootstrap = Join-Path $runsRoot ("xunfei-4b-{0}-{1}-bootstrap.json" -f $Split, $RunSuffix)
    Push-Location $projectRoot
    try {
        & $PythonExe -B -m evaluation.bootstrap_compare --evaluations $evaluationDirs --output $bootstrap
        $bootstrapExit = $LASTEXITCODE
    }
    finally {
        Pop-Location
    }
    Write-QueueStatus "BOOTSTRAP_FINISHED exit_code=$bootstrapExit output=$bootstrap"
}
else {
    Write-QueueStatus "COMPARISON_SKIPPED evaluations=$($evaluationDirs.Count)/$($experiments.Count)"
}

Write-QueueStatus "QUEUE_FINISHED"
