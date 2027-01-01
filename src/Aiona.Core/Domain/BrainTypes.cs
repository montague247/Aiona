using Charon.Security;

namespace Aiona.Core.Domain;

/// <summary>Operational mode of the central Aiona Brain state machine.</summary>
public enum BrainMode
{
    Standby,
    ActiveListening,
    Thinking,
    Speaking,
    Registering
}

/// <summary>Fine-grained activity phase reported to UI clients and telemetry.</summary>
public enum ActivityPhase
{
    Idle,
    Listening,
    Transcribing,
    Thinking,
    Speaking,
    Registering
}

/// <summary>Trust tier derived from voice biometrics and step-up verification.</summary>
public enum SpeakerTrustLevel
{
    Guest = 0,
    Verified = 1,
    StepUpVerified = 2
}

/// <summary>Authorization risk level assigned to every executable tool.</summary>
public enum ToolRiskTier
{
    Tier0ReadOnly = 0,
    Tier1Personal = 1,
    Tier2ConfirmRequired = 2,
    Tier3Blocked = 3
}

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

/// <summary>Immutable context representing one user turn entering the Brain pipeline.</summary>
public sealed record TurnContext(
    string TurnId,
    string SessionId,
    string NodeId,
    string Room,
    string Language,
    string Utterance,
    SpeakerIdentity Speaker,
    bool IsVoiceTurn,
    DateTimeOffset ReceivedAtUtc);

/// <summary>Completed Brain turn output ready for TTS playback and memory archiving.</summary>
public sealed record TurnResponse(
    string TurnId,
    string ReplyText,
    string Language,
    string ModelId,
    IReadOnlyList<string> ToolCallsExecuted,
    long DurationMs,
    bool Cancelled = false);

/// <summary>Real-time audio output telemetry rendered by Web/PySide6 Corona visualizers.</summary>
public sealed record CoronaTelemetry(
    double OutputLevel,
    double OutputDbfs,
    float[] FftBands,
    bool Speaking);

/// <summary>Snapshot of the Brain's runtime state broadcast to clients.</summary>
public sealed record BrainStateSnapshot(
    string Title,
    BrainMode Mode,
    ActivityPhase Phase,
    double InactivityTimeoutSeconds,
    double? InactivityRemainingSeconds,
    string WakewordModel,
    string ActiveOllamaModel,
    string ActiveTtsVoice,
    SpeakerIdentity CurrentSpeaker,
    CoronaTelemetry Corona,
    DateTimeOffset TimestampUtc);
