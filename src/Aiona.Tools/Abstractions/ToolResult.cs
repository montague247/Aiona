namespace Aiona.Tools.Abstractions;

public sealed record ToolResult(
    string ToolName,
    bool Succeeded,
    string SummaryJson,
    string SpokenHint,
    bool RequiresConfirmation = false,
    ToolConfirmationChallenge? ConfirmationChallenge = null);
