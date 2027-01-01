namespace Aiona.Tools.Abstractions;

public sealed record ToolConfirmationChallenge(
    string Nonce,
    string ToolName,
    string ArgumentsHash,
    string SpeakerId,
    string PromptText,
    DateTimeOffset ExpiresAtUtc);
