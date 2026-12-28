function Assert-Unredirected([string] $Path) {
    $item = Get-Item -LiteralPath $Path -Force
    while ($null -ne $item) {
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Redirected path' }
        $item = if ($item -is [IO.FileInfo]) { $item.Directory } else { $item.Parent }
    }
}

function Assert-UniqueJsonNames([System.Text.Json.JsonElement] $Item) {
    if ($Item.ValueKind -eq 'Object') {
        $names = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
        foreach ($field in $Item.EnumerateObject()) {
            if (-not $names.Add($field.Name)) { throw 'Duplicate report field' }
            Assert-UniqueJsonNames $field.Value
        }
    } elseif ($Item.ValueKind -eq 'Array') {
        foreach ($child in $Item.EnumerateArray()) { Assert-UniqueJsonNames $child }
    }
}

function Read-BoundedJson([string] $Path, [int] $Maximum, [switch] $ReportEnvelope, [switch] $WorkflowFallback) {
    Assert-Unredirected $Path
    $stream = [IO.File]::OpenRead($Path)
    try {
        if ($stream.Length -gt $Maximum) { throw 'JSON exceeds approved size' }
        $bytes = [byte[]]::new([int]$stream.Length)
        $stream.ReadExactly($bytes)
        if ($stream.ReadByte() -ne -1) { throw 'JSON changed during read' }
        $json = [Text.UTF8Encoding]::new($false, $true).GetString($bytes)
        if ($ReportEnvelope) {
            $options = [System.Text.Json.JsonDocumentOptions]::new()
            $options.MaxDepth = 30
            $document = [System.Text.Json.JsonDocument]::Parse($json, $options)
            try {
                $root = $document.RootElement
                if ($root.ValueKind -ne 'Object') { throw 'Invalid report envelope' }
                Assert-UniqueJsonNames $root
                $version = 0
                $exitStatus = 0
                $versionField = $root.GetProperty('format_version')
                $statusField = $root.GetProperty('exit_code')
                $cleanup = $root.GetProperty('cleanup_confirmed').ValueKind
                if ($versionField.ValueKind -ne 'Number' -or -not $versionField.TryGetInt32([ref]$version) -or $version -ne 1 -or
                    $statusField.ValueKind -ne 'Number' -or -not $statusField.TryGetInt32([ref]$exitStatus) -or $exitStatus -notin 0,1,2 -or
                    $cleanup -notin 'True','False') { throw 'Invalid report envelope' }
                $reason = $root.GetProperty('reason').ValueKind
                $fields = @($root.EnumerateObject()).Count
                if ($fields -eq 4) {
                    if ($cleanup -ne 'False' -or $reason -ne 'String') { throw 'Invalid failure report' }
                    $workflowReason = $root.GetProperty('reason').GetString() -cin @('artifact_missing', 'artifact_invalid', 'artifact_exit_mismatch')
                    if ($exitStatus -ne 2 -and -not ($WorkflowFallback -and $exitStatus -eq 1 -and $workflowReason)) {
                        throw 'Invalid failure report'
                    }
                } else {
                    if ($fields -ne 15 -or $reason -notin 'Null','String' -or
                        $root.GetProperty('cancelled').ValueKind -notin 'True','False' -or
                        $root.GetProperty('campaign_seconds').ValueKind -ne 'Number' -or
                        $root.GetProperty('external_cost_usd').ValueKind -ne 'Number' -or
                        $root.GetProperty('external_cost_usd').GetDouble() -ne 0 -or
                        $root.GetProperty('review_status').ValueKind -ne 'String' -or
                        $root.GetProperty('run_id').ValueKind -ne 'String' -or
                        $root.GetProperty('findings').ValueKind -ne 'Array') { throw 'Invalid measurement report' }
                    foreach ($name in 'identity','provenance','requests','metrics','cases') {
                        if ($root.GetProperty($name).ValueKind -ne 'Object') { throw 'Invalid measurement report' }
                    }
                }
            } finally { $document.Dispose() }
        }
        $value = $json | ConvertFrom-Json -AsHashtable -Depth 30
        @{Bytes=$bytes; Value=$value}
    } finally { $stream.Dispose() }
}

function Publish-LiveEvaluationReport([string] $Path, [byte[]] $Bytes, [switch] $WorkflowFallback) {
    $final = [IO.Path]::GetFullPath($Path)
    $directory = [IO.Path]::GetDirectoryName($final)
    Assert-Unredirected $directory
    $pending = Join-Path $directory ('.km029-report-' + [guid]::NewGuid().ToString('N') + '.tmp')
    $owned = $false
    try {
        $file = [IO.File]::Open($pending, 'CreateNew', 'Write', 'None')
        $owned = $true
        try { $file.Write($Bytes, 0, $Bytes.Length) } finally { $file.Dispose() }
        $null = Read-BoundedJson $pending 262144 -ReportEnvelope -WorkflowFallback:$WorkflowFallback
        [IO.File]::Move($pending, $final)
        $owned = $false
    } finally {
        if ($owned) { [IO.File]::Delete($pending) }
    }
}

function Resolve-LiveEvaluationArtifact([string] $Directory, [Nullable[int]] $ExitCode) {
    Assert-Unredirected $Directory
    $report = Join-Path $Directory 'report.json'
    try {
        $primary = (Read-BoundedJson $report 262144 -ReportEnvelope).Value
        if ($null -eq $ExitCode -or $primary.exit_code -eq $ExitCode) {
            $code = $ExitCode ?? $(if ($primary.exit_code -eq 1) { 1 } else { 2 })
            return @{Path=$report; ExitCode=$code}
        }
        $reason = 'artifact_exit_mismatch'
    } catch {
        $reason = if (Test-Path -LiteralPath $report) { 'artifact_invalid' } else { 'artifact_missing' }
    }
    $code = if ($ExitCode -eq 1) { 1 } else { 2 }
    $fallback = Join-Path $Directory 'fallback.json'
    $data = @{format_version=1; exit_code=$code; reason=$reason; cleanup_confirmed=$false} | ConvertTo-Json -Compress
    Publish-LiveEvaluationReport $fallback ([Text.Encoding]::UTF8.GetBytes($data)) -WorkflowFallback
    $null = Read-BoundedJson $fallback 262144 -ReportEnvelope -WorkflowFallback
    return @{Path=$fallback; ExitCode=$code}
}

