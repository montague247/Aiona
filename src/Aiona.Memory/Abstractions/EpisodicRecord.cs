namespace Aiona.Memory.Abstractions;

/// <summary>Tier 3: Autobiographical timestamped interaction summary.</summary>
public sealed record EpisodicRecord(
    string EpisodeId,
    string? SpeakerId,
    MemoryVisibility Visibility,
    DateTimeOffset OccurredAtUtc,
    string Language,
    string Room,
    string Summary,
    IReadOnlyList<string> Entities,
    double Importance,
    int RecallCount,
    DateTimeOffset? LastRecalledAtUtc,
    float[]? Embedding = null);
