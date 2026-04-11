$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot

$commands = @(
    @{ Name = "CookingAgent"; Command = "uv run python -m src.a2a.server cooking" }
    @{ Name = "BoardGameAgent"; Command = "uv run python -m src.a2a.server board-game" }
    @{ Name = "SportsAgent"; Command = "uv run python -m src.a2a.server sports" }
    @{ Name = "MoviesAgent"; Command = "uv run python -m src.a2a.server movies" }
    @{ Name = "GenericQuestionAgent"; Command = "uv run python -m src.a2a.server generic" }
    @{ Name = "OrchestratorAgent"; Command = "uv run python -m src.a2a.server orchestrator" }
    @{ Name = "CLI-Client"; Command = "uv run python main.py" }
)

function New-EncodedCommand {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Name,

        [Parameter(Mandatory = $true)]
        [string]$Command
    )

    $script = @"
Set-Location -LiteralPath '$repoRoot'
`$Host.UI.RawUI.WindowTitle = '$Name'
$Command
"@

    return [Convert]::ToBase64String([System.Text.Encoding]::Unicode.GetBytes($script))
}

if (Get-Command wt -ErrorAction SilentlyContinue) {
    $argumentList = @()

    foreach ($entry in $commands) {
        $encodedCommand = New-EncodedCommand -Name $entry.Name -Command $entry.Command
        $argumentList += @(
            "new-tab"
            "--title"
            $entry.Name
            "--startingDirectory"
            $repoRoot
            "pwsh"
            "-NoExit"
            "-EncodedCommand"
            $encodedCommand
            ";"
        )
    }

    if ($argumentList.Count -gt 0) {
        $argumentList = $argumentList[0..($argumentList.Count - 2)]
    }

    Start-Process -FilePath "wt" -WorkingDirectory $repoRoot -ArgumentList $argumentList | Out-Null
}
else {
    foreach ($entry in $commands) {
        $encodedCommand = New-EncodedCommand -Name $entry.Name -Command $entry.Command

        Start-Process -FilePath "pwsh" -WorkingDirectory $repoRoot -ArgumentList @(
            "-NoExit"
            "-EncodedCommand"
            $encodedCommand
        ) | Out-Null
    }
}