using System.Security.Cryptography;
using System.Text;
using Aiona.Core.Domain;
using Aiona.Tools.Abstractions;

namespace Aiona.Tools.Policy;

/// <summary>Enforces speaker trust levels (aligned with Charon SecurityLevel) and Tier-2 spoken confirmation nonces.</summary>
public sealed class SpeakerToolPolicyEvaluator : IToolPolicyEvaluator
{
    public ToolConfirmationChallenge? Evaluate(
        ToolDescriptor tool,
        string argumentsJson,
        ToolExecutionContext context,
        out string? denialReason)
    {
        denialReason = null;

        switch (tool.RiskTier)
        {
            case ToolRiskTier.Tier0ReadOnly:
                return null;

            case ToolRiskTier.Tier1Personal:
                if (!context.Speaker.IsVerified)
                {
                    denialReason = $"Tool '{tool.Name}' requires a verified speaker identity.";
                }

                return null;

            case ToolRiskTier.Tier2ConfirmRequired:
                if (context.Speaker.TrustLevel < SpeakerTrustLevel.Verified)
                {
                    denialReason = $"Sensitive tool '{tool.Name}' cannot be invoked by an unverified guest.";
                    return null;
                }

                if (!string.IsNullOrWhiteSpace(context.ConfirmationNonce))
                {
                    return null;
                }

                var argHash = ComputeHash(argumentsJson);
                return new ToolConfirmationChallenge(
                    Nonce: Guid.NewGuid().ToString("N")[..8],
                    ToolName: tool.Name,
                    ArgumentsHash: argHash,
                    SpeakerId: context.Speaker.SpeakerId,
                    PromptText: $"Please confirm running {tool.Name}.",
                    ExpiresAtUtc: DateTimeOffset.UtcNow.AddSeconds(20));

            case ToolRiskTier.Tier3Blocked:
            default:
                denialReason = $"Tool '{tool.Name}' is blocked from voice execution (Tier 3 critical action).";
                return null;
        }
    }

    public bool VerifyConfirmation(
        ToolConfirmationChallenge challenge,
        string providedNonce,
        SpeakerIdentity speaker,
        DateTimeOffset nowUtc)
    {
        return nowUtc <= challenge.ExpiresAtUtc
               && speaker.TrustLevel >= SpeakerTrustLevel.Verified
               && string.Equals(speaker.SpeakerId, challenge.SpeakerId, StringComparison.OrdinalIgnoreCase)
               && string.Equals(challenge.Nonce, providedNonce, StringComparison.Ordinal);
    }

    public static string ComputeHash(string value)
    {
        var bytes = SHA256.HashData(Encoding.UTF8.GetBytes(value));
        return Convert.ToHexString(bytes)[..16];
    }
}
