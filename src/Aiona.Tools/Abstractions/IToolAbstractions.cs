using Aiona.Core.Domain;

namespace Aiona.Tools.Abstractions;

public sealed record ToolDescriptor(
    string Name,
    string Description,
    ToolRiskTier RiskTier,
    string ParametersSchemaJson,
    string TtsFormattingHint,
    string Source = "builtin");

public sealed record ToolExecutionContext(
    string TurnId,
    string SessionId,
    string Room,
    SpeakerIdentity Speaker,
    string? ConfirmationNonce = null);

public sealed record ToolResult(
    string ToolName,
    bool Succeeded,
    string SummaryJson,
    string SpokenHint,
    bool RequiresConfirmation = false,
    ToolConfirmationChallenge? ConfirmationChallenge = null);

public sealed record ToolConfirmationChallenge(
    string Nonce,
    string ToolName,
    string ArgumentsHash,
    string SpeakerId,
    string PromptText,
    DateTimeOffset ExpiresAtUtc);

public interface IAionaTool
{
    ToolDescriptor Descriptor { get; }
    Task<ToolResult> ExecuteAsync(string argumentsJson, ToolExecutionContext context, CancellationToken cancellationToken = default);
}

public interface IToolPolicyEvaluator
{
    ToolConfirmationChallenge? Evaluate(ToolDescriptor tool, string argumentsJson, ToolExecutionContext context, out string? denialReason);
    bool VerifyConfirmation(ToolConfirmationChallenge challenge, string providedNonce, SpeakerIdentity speaker, DateTimeOffset nowUtc);
}

public interface IToolRegistry
{
    void Register(IAionaTool tool);
    IReadOnlyList<ToolDescriptor> ListAll();
    IReadOnlyList<ToolDescriptor> SelectRelevant(string utterance, int maxCount = 10);
    Task<ToolResult> ExecuteAsync(string toolName, string argumentsJson, ToolExecutionContext context, CancellationToken cancellationToken = default);
}
