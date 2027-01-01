namespace Aiona.Memory.Abstractions;

/// <summary>Tier 2: Active conversation scratchpad and locked language/topic state.</summary>
public sealed record WorkingSessionState(
    string SessionId,
    string? ActiveSpeakerId,
    string LockedLanguage,
    string? ActiveTopic,
    string CompressedSummary,
    IReadOnlyList<WorkingTurn> RecentTurns);
