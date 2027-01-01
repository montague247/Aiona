namespace Aiona.Memory.Abstractions;

/// <summary>Tier 1: Ephemeral perceptual event (VAD, wakeword, speaker hit, room context).</summary>
public sealed record SensoryEvent(
    string Kind,
    string NodeId,
    string Room,
    string? SpeakerId,
    double Score,
    string Summary,
    DateTimeOffset OccurredAtUtc);
