namespace Aiona.Memory.Abstractions;

/// <summary>Tier 6: Future reminder, speaker-arrival message, or event trigger.</summary>
public sealed record ProspectiveIntention(
    string IntentionId,
    string? TargetSpeakerId,
    string? TargetRoom,
    ProspectiveTriggerKind TriggerKind,
    DateTimeOffset? TriggerAtUtc,
    string? EventKey,
    string Message,
    bool Completed,
    DateTimeOffset CreatedAtUtc);
