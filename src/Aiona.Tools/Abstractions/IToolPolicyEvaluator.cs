using Aiona.Core.Domain;

namespace Aiona.Tools.Abstractions;

public interface IToolPolicyEvaluator
{
    ToolConfirmationChallenge? Evaluate(ToolDescriptor tool, string argumentsJson, ToolExecutionContext context, out string? denialReason);
    bool VerifyConfirmation(ToolConfirmationChallenge challenge, string providedNonce, SpeakerIdentity speaker, DateTimeOffset nowUtc);
}
