[CmdletBinding(DefaultParameterSetName = 'Compare')]
param(
    [Parameter(Mandatory)] [string] $Python,
    [Parameter(Mandatory)] [string] $OllamaExe,
    [Parameter(Mandatory)] [string] $DockerExe,
    [Parameter(Mandatory)] [string] $Models,
    [Parameter(Mandatory)] [string] $PrivateRoot,
    [Parameter(Mandatory)] [string] $Report,
    [Parameter(Mandatory)] [ValidatePattern('^[a-f0-9]{40}$')] [string] $Revision,
    [Parameter(Mandatory)] [ValidatePattern('^[a-f0-9]{64}$')] [string] $ExpectedSourceSha256,
    [Parameter(Mandatory)] [string] $DockerConfig,
    [Parameter(ParameterSetName = 'Compare')] [switch] $Compare,
    [Parameter(Mandatory, ParameterSetName = 'ReportOnly')] [switch] $ReportOnly,
    [Parameter(Mandatory, ParameterSetName = 'Write')] [string] $WriteBaseline,
    [string] $ReviewerSid,
    [ValidateSet(18)] [int] $MaxCases = 18,
    [ValidateSet(0)] [int] $MaxCostUsd = 0,
    [Parameter(ParameterSetName = 'Compare')]
    [Parameter(ParameterSetName = 'ReportOnly')] [switch] $Actions
)

. (Join-Path $PSScriptRoot 'live-evaluation-artifact.ps1')

$clock = [Diagnostics.Stopwatch]::StartNew()
$entryEpoch = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0
$ErrorActionPreference = 'Stop'
$code = 2
$ownsWork = $false
$ownsReview = $false
$summary = $null
$proposedReference = $null
$cleanupFailed = $false
$safeReport = $false
$childActive = $false
$childStarted = $false
$captureCleaned = $false
$reportPath = $null
$initializationReason = 'launcher_initialization_failed'

function Assert-SetupTime {
    if ($clock.Elapsed.TotalSeconds -ge 300) { throw 'Setup deadline' }
}

function Invoke-GitInventory([string[]] $Arguments) {
    Assert-SetupTime
    $start = [Diagnostics.ProcessStartInfo]::new($git)
    $start.UseShellExecute = $false
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    foreach ($argument in $Arguments) { $start.ArgumentList.Add($argument) }
    $proc = [Diagnostics.Process]::Start($start)
    try {
        $stdout = $proc.StandardOutput.ReadToEndAsync()
        $stderr = $proc.StandardError.ReadToEndAsync()
        $remaining = [Math]::Max(0, [int](300000 - $clock.Elapsed.TotalMilliseconds))
        if (-not $proc.WaitForExit($remaining) -or $proc.ExitCode -ne 0) { throw 'Source inventory failed' }
        $remaining = [Math]::Max(0, [int](300000 - $clock.Elapsed.TotalMilliseconds))
        if (-not [Threading.Tasks.Task]::WaitAll([Threading.Tasks.Task[]]@($stdout, $stderr), $remaining)) { throw 'Source inventory incomplete' }
        $stdout.Result -split '\r?\n' | Where-Object { $_ }
    } finally {
        if (-not $proc.HasExited) { $proc.Kill(); [void]$proc.WaitForExit(1000) }
        $proc.Dispose()
    }
}

function Set-PrivateDirectory([string] $Path, [Security.Principal.SecurityIdentifier[]] $Sids) {
    $acl = [Security.AccessControl.DirectorySecurity]::new()
    $acl.SetAccessRuleProtection($true, $false)
    $acl.SetOwner($processSid)
    foreach ($sid in $Sids) {
        $acl.AddAccessRule([Security.AccessControl.FileSystemAccessRule]::new(
            $sid, 'FullControl', 'ContainerInherit,ObjectInherit', 'None', 'Allow'))
    }
    Set-Acl -LiteralPath $Path -AclObject $acl
}

function Write-NewFile([string] $Path, [byte[]] $Bytes) {
    $file = [IO.File]::Open($Path, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
    try { $file.Write($Bytes, 0, $Bytes.Length) } finally { $file.Dispose() }
}

function Confirm-OwnedDirectory([string] $Path, [string] $Expected) {
    Assert-Unredirected $Path
    if ((Resolve-Path -LiteralPath $Path).Path -cne $Expected -or
        (Get-Acl -LiteralPath $Path).GetOwner([Security.Principal.SecurityIdentifier]) -ne $processSid) {
        throw 'Cleanup ownership mismatch'
    }
}

function Get-TeardownLimit([double] $Ceiling) {
    $marker = Join-Path $work 'teardown.deadline'
    if (-not (Test-Path -LiteralPath $marker -PathType Leaf)) { return $Ceiling }
    $value = (Read-BoundedJson $marker 1024).Value.epoch
    if (($value -isnot [double] -and $value -isnot [long]) -or -not [double]::IsFinite($value)) { throw 'Invalid teardown deadline' }
    [Math]::Min($Ceiling, $value - $entryEpoch)
}

try {
    $repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
    $rootPrefix = $repo.TrimEnd('\') + '\'
    $reportPath = [IO.Path]::GetFullPath($Report)
    Assert-Unredirected ([IO.Path]::GetDirectoryName($reportPath))
    if ($reportPath.StartsWith($rootPrefix, 'OrdinalIgnoreCase') -or (Test-Path -LiteralPath $reportPath)) { throw 'Preflight report path rejected' }
    $requestedPrivate = [IO.Path]::GetFullPath($PrivateRoot)
    if ($reportPath.StartsWith($requestedPrivate.TrimEnd('\') + '\', 'OrdinalIgnoreCase')) { throw 'Preflight report path rejected' }
    $safeReport = $true
    Assert-Unredirected $requestedPrivate
    $private = (Resolve-Path -LiteralPath $requestedPrivate).Path
    $work = Join-Path $private 'km029-source'
    $capture = Join-Path $work 'capture'
    $review = Join-Path $private 'km029-review'
    $privatePrefix = $private.TrimEnd('\') + '\'
    $processSid = [Security.Principal.WindowsIdentity]::GetCurrent().User
    if (-not $ReviewerSid) { $ReviewerSid = $processSid.Value }
    $reviewSid = [Security.Principal.SecurityIdentifier]::new($ReviewerSid)
    if ($private.Equals($repo, 'OrdinalIgnoreCase') -or $private.StartsWith($rootPrefix, 'OrdinalIgnoreCase') -or
        $reportPath.StartsWith($rootPrefix, 'OrdinalIgnoreCase') -or $reportPath.StartsWith($privatePrefix, 'OrdinalIgnoreCase') -or
        (Test-Path -LiteralPath $work) -or (Test-Path -LiteralPath $review) -or (Test-Path -LiteralPath $reportPath)) {
        throw 'Preflight path rejected'
    }
    $initializationReason = 'launcher_preflight_failed'
    if ($WriteBaseline) {
        $WriteBaseline = [IO.Path]::GetFullPath($WriteBaseline)
        Assert-Unredirected ([IO.Path]::GetDirectoryName($WriteBaseline))
        if ($WriteBaseline.StartsWith($rootPrefix, 'OrdinalIgnoreCase') -or $WriteBaseline.StartsWith($privatePrefix, 'OrdinalIgnoreCase') -or
            $WriteBaseline.Equals($reportPath, 'OrdinalIgnoreCase') -or (Test-Path -LiteralPath $WriteBaseline)) {
            throw 'Candidate reference path rejected'
        }
    }
    $git = (Get-Command git.exe -CommandType Application).Source
    $headRevision = Invoke-GitInventory @('-C', $repo, 'rev-parse', 'HEAD')
    if ($headRevision -cne $Revision) { throw 'Revision mismatch' }
    foreach ($binary in @($Python, $OllamaExe, $DockerExe)) {
        if (-not [IO.Path]::IsPathFullyQualified($binary)) { throw 'An executable is not absolute' }
        Assert-Unredirected $binary
    }
    if (-not [IO.Path]::IsPathFullyQualified($Models)) { throw 'Models path is not absolute' }
    Assert-Unredirected $Models
    if (-not [IO.Path]::IsPathFullyQualified($DockerConfig)) { throw 'Run configuration path is not absolute' }
    Assert-Unredirected $DockerConfig
    Assert-SetupTime

    New-Item -ItemType Directory -Path $work | Out-Null
    $ownsWork = $true
    Set-PrivateDirectory $work @($processSid)
    New-Item -ItemType Directory -Path $review | Out-Null
    $ownsReview = $true
    Set-PrivateDirectory $review @($processSid, $reviewSid)

    # Copy only source and frozen evaluation inputs. Copying from the working
    # tree also supports an independently reviewed, uncommitted candidate.
    $files = @(Invoke-GitInventory @('-C', $repo, '-c', 'core.quotepath=false', 'ls-files', '--', 'backend/app', 'backend/migrations', 'backend/uv.lock', 'backend/pyproject.toml', 'backend/eval_checks.py', 'backend/eval_dataset.py', 'backend/eval_judge.py', 'backend/eval_runner.py', 'evals/baseline.json', 'evals/datasets'))
    $files += @('backend/eval_live.py', 'scripts/run-live-evaluation.ps1', 'scripts/live-evaluation-artifact.ps1', '.github/workflows/live-evaluation.yml', 'context/specs/22-live-evaluation-and-hw8-delivery.md')
    $manifest = foreach ($file in ($files | Sort-Object -Unique -CaseSensitive)) {
        Assert-SetupTime
        if ($file -notmatch '^[a-zA-Z0-9_./-]+$' -or $file -match '(^|/)\.(?:env|\.)(?:/|$)') { throw 'Source path rejected' }
        $source = Join-Path $repo $file
        Assert-Unredirected $source
        $target = Join-Path $capture $file
        [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($target)) | Out-Null
        [IO.File]::Copy($source, $target)
        '{0}  {1}' -f (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash.ToLowerInvariant(), $file
    }
    $manifestBytes = [Text.Encoding]::UTF8.GetBytes(($manifest -join "`n") + "`n")
    $sourceHash = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($manifestBytes)).ToLowerInvariant()
    if ($sourceHash -cne $ExpectedSourceSha256) { throw 'Source manifest mismatch' }
    $reference = Join-Path $work 'baseline.json'
    if (-not $ReportOnly) { [IO.File]::Copy((Join-Path $capture 'evals/baseline.json'), $reference) }
    $invocation = [ordered]@{
        revision = $Revision; source_sha256 = $sourceHash; python = $Python; ollama = $OllamaExe; docker = $DockerExe
        docker_config = $DockerConfig; models = $Models; private_root = $private; reviewer_sid = $ReviewerSid
        report = if ($Actions) { '<actions-owned-report>' } else { $reportPath }
        mode = if ($WriteBaseline) { 'write' } elseif ($ReportOnly) { 'report-only' } else { 'compare' }; candidate_reference = $WriteBaseline
        actions = [bool]$Actions; max_cases = $MaxCases; max_cost_usd = $MaxCostUsd
    }
    $invocationBytes = [Text.Encoding]::UTF8.GetBytes(($invocation | ConvertTo-Json -Compress))
    $invocationSha = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($invocationBytes)).ToLowerInvariant()
    $candidate = Join-Path $work 'candidate.json'
    $localReport = Join-Path $work 'report.json'
    $runArgs = @('-E', '-s', '-B', '-X', 'utf8', (Join-Path $capture 'backend/eval_runner.py'), '--live',
        '--report', $localReport, '--review-directory', $review, '--docker-exe', $DockerExe,
        '--ollama-exe', $OllamaExe, '--models', $Models, '--revision', $Revision, '--source-sha256', $sourceHash,
        '--control', $work, '--docker-config', $DockerConfig, '--invocation-sha256', $invocationSha,
        '--launcher-epoch', $entryEpoch.ToString([Globalization.CultureInfo]::InvariantCulture),
        '--max-cases', [string]$MaxCases, '--max-cost-usd', [string]$MaxCostUsd)
    if ($WriteBaseline) { $runArgs += @('--write-baseline', $candidate) }
    elseif ($ReportOnly) { $runArgs += '--report-only' }
    else { $runArgs += @('--compare', $reference) }
    if ($Actions) { $runArgs += '--actions' }
    $privatePython = [Diagnostics.ProcessStartInfo]::new($Python)
    $privatePython.UseShellExecute = $false
    $privatePython.WorkingDirectory = $work
    $privatePython.Environment.Clear()
    foreach ($key in @('SystemRoot', 'WINDIR', 'USERPROFILE', 'LOCALAPPDATA', 'APPDATA', 'ProgramFiles', 'TEMP', 'TMP', 'PATH')) {
        $value = [Environment]::GetEnvironmentVariable($key)
        if ($null -ne $value) { $privatePython.Environment.Add($key, $value) }
    }
    foreach ($argument in $runArgs) { $privatePython.ArgumentList.Add($argument) }
    Assert-SetupTime
    $child = [Diagnostics.Process]::Start($privatePython)
    $childStarted = $true
    try {
        $limit = 300
        $hardLimit = 360
        while (-not $child.WaitForExit(100)) {
            if ($limit -eq 300 -and $clock.Elapsed.TotalSeconds -lt 300 -and (Test-Path -LiteralPath (Join-Path $work 'setup.complete') -PathType Leaf)) {
                $limit = 3660
                $hardLimit = 3660
            }
            if (-not $captureCleaned -and (Test-Path -LiteralPath (Join-Path $work 'teardown.deadline') -PathType Leaf)) {
                $limit = Get-TeardownLimit $hardLimit
            }
            if ($clock.Elapsed.TotalSeconds -ge $limit) { throw 'Campaign deadline' }
            if ($limit -eq 3660 -and $clock.Elapsed.TotalSeconds -ge 3600 -and -not (Test-Path -LiteralPath (Join-Path $work 'stop'))) {
                Write-NewFile (Join-Path $work 'stop') ([byte[]]@(1))
            }
            if (-not $captureCleaned -and (Test-Path -LiteralPath (Join-Path $work 'capture.ready') -PathType Leaf)) {
                Confirm-OwnedDirectory $work (Join-Path $private 'km029-source')
                Assert-Unredirected $capture
                if ((Resolve-Path -LiteralPath $capture).Path -cne (Join-Path $work 'capture')) { throw 'Capture cleanup path mismatch' }
                Remove-Item -LiteralPath $capture -Recurse
                if ((Test-Path -LiteralPath $capture) -or $clock.Elapsed.TotalSeconds -ge $limit) { throw 'Capture cleanup unconfirmed' }
                Write-NewFile (Join-Path $work 'capture.cleaned') ([byte[]]@(1))
                $captureCleaned = $true
                $reviewSeconds = if ($Actions) { 300 } else { 1200 }
                $limit = [Math]::Min(3660 + $reviewSeconds + 5, $clock.Elapsed.TotalSeconds + $reviewSeconds + 5)
            }
        }
    } finally {
        if (-not $child.HasExited) {
            try {
                if (-not (Test-Path -LiteralPath (Join-Path $work 'stop'))) { Write-NewFile (Join-Path $work 'stop') ([byte[]]@(1)) }
                $ceiling = [Math]::Min($(if ($captureCleaned) { $limit } else { $hardLimit }), $clock.Elapsed.TotalSeconds + 60)
                while (-not $child.HasExited) {
                    $deadline = if ($captureCleaned) { $ceiling } else { Get-TeardownLimit $ceiling }
                    $remaining = [Math]::Max(0, [int](1000 * ($deadline - $clock.Elapsed.TotalSeconds)))
                    if ($remaining -eq 0) { break }
                    [void]$child.WaitForExit([Math]::Min($remaining, 100))
                }
            } catch { $cleanupFailed = $true }
        }
        $childActive = -not $child.HasExited
        if (-not $childActive -and $child.ExitCode -in 0, 1, 2) { $code = $child.ExitCode }
        $child.Dispose()
    }
} catch {
    if ($code -ne 1) { $code = 2 }
    Write-Output 'KM029 launcher_failed'
} finally {
    # Acquire one validated report after the child ownership path has finished.
    if ($childStarted -and -not $childActive) {
        try {
            if (Test-Path -LiteralPath $localReport -PathType Leaf) {
                $summary = (Read-BoundedJson $localReport 262144 -ReportEnvelope).Value
            } else { $initializationReason = 'launcher_report_missing' }
        } catch { $initializationReason = 'launcher_report_invalid' }
    }

    if ($null -ne $summary -and $summary.exit_code -eq 1) { $code = 1 }
    elseif ($code -ne 1 -and ($code -ne 0 -or $null -eq $summary -or
        $summary.exit_code -ne 0 -or -not $summary.cleanup_confirmed)) { $code = 2 }

    if ($code -eq 0 -and $WriteBaseline) {
        try { $proposedReference = (Read-BoundedJson $candidate 131072).Bytes }
        catch { $code = 2 }
    }

    try {
        $startedCampaign = $ownsWork -and (Test-Path -LiteralPath (Join-Path $work 'campaign.started'))
        if ($childActive -or ($startedCampaign -and ($null -eq $summary -or -not $summary.cleanup_confirmed))) {
            throw 'Campaign cleanup unconfirmed'
        }
        if ($ownsReview -and (Test-Path -LiteralPath $review)) {
            Confirm-OwnedDirectory $review (Join-Path $private 'km029-review')
            foreach ($name in @('request.json', 'response.pending.json', 'response.json')) {
                $file = Join-Path $review $name
                if (Test-Path -LiteralPath $file -PathType Leaf) { Assert-Unredirected $file; Remove-Item -LiteralPath $file }
            }
            [IO.Directory]::Delete($review, $false)
        }
        if ($ownsWork -and (Test-Path -LiteralPath $work)) {
            Confirm-OwnedDirectory $work (Join-Path $private 'km029-source')
            Remove-Item -LiteralPath $work -Recurse
        }
    } catch {
        $cleanupFailed = $true
        if ($code -ne 1) { $code = 2 }
        Write-Output 'KM029 launcher_cleanup_failed'
    }
}

try {
    if ($code -eq 0 -and $null -ne $proposedReference) {
        try { Write-NewFile $WriteBaseline $proposedReference } catch { $code = 2 }
    }
    if ($null -ne $summary) {
        if ($summary.exit_code -ne $code -and $summary.Contains('findings')) { $summary.findings += 'KM029 launcher_result_changed' }
        $summary.exit_code = $code
        if ($cleanupFailed) { $summary.cleanup_confirmed = $false }
        $bytes = [Text.Encoding]::UTF8.GetBytes(($summary | ConvertTo-Json -Depth 30) + "`n")
        Publish-LiveEvaluationReport $reportPath $bytes
    } elseif ($safeReport -and -not (Test-Path -LiteralPath $reportPath)) {
        $fallback = @{format_version=1; exit_code=$code; reason=$initializationReason; cleanup_confirmed=$false} | ConvertTo-Json -Compress
        Publish-LiveEvaluationReport $reportPath ([Text.Encoding]::UTF8.GetBytes($fallback))
    }
} catch {
    if ($code -ne 1) { $code = 2 }
    Write-Output 'KM029 report_write_failed'
}
exit $code
