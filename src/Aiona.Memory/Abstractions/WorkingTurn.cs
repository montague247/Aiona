namespace Aiona.Memory.Abstractions;

/// <summary>Tier 2: Active session turn inside Working Memory.</summary>
public sealed record WorkingTurn(
    string Role,
    string SpeakerName,
    string Language,
    string Content,
    DateTimeOffset TimestampUtc);
