using Charon.Security;

namespace Aiona.Core.Domain;

/// <summary>Recognized speaker attribution and confidence metadata.</summary>
public sealed record SpeakerIdentity(
    string SpeakerId,
    string DisplayName,
    double Confidence,
    double Margin,
    SpeakerTrustLevel TrustLevel,
    DateTimeOffset IdentifiedAtUtc)
{
    public static SpeakerIdentity AnonymousGuest(DateTimeOffset? timestamp = null) =>
        new("guest", "Guest", 0.0, 0.0, SpeakerTrustLevel.Guest, timestamp ?? DateTimeOffset.UtcNow);

    /// <summary>True when speaker confidence passes biometric verification for personal access.</summary>
    public bool IsVerified => TrustLevel >= SpeakerTrustLevel.Verified;

    /// <summary>Creates a Charon SecurityLevel5 cipher instance for encrypted private speaker memory payloads.</summary>
    public static SecurityLevel CreateVaultCipher() => new SecurityLevel5();
}
