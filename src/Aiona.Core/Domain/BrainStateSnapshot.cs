namespace Aiona.Core.Domain;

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
