using Aiona.Core.Domain;

namespace Aiona.Memory.Abstractions;

public enum MemoryVisibility
{
    Household,
    Private,
    System
}

public enum ProspectiveTriggerKind
{
    Time,
    SpeakerArrival,
    Event,
    Cron
}

/// <summary>Tier 1: Ephemeral perceptual event (VAD, wakeword, speaker hit, room context).</summary>
public sealed record SensoryEvent(
    string Kind,
    string NodeId,
    string Room,
    string? SpeakerId,
    double Score,
    string Summary,
    DateTimeOffset OccurredAtUtc);

/// <summary>Tier 2: Active session turn inside Working Memory.</summary>
public sealed record WorkingTurn(
    string Role,
    string SpeakerName,
    string Language,
    string Content,
    DateTimeOffset TimestampUtc);

/// <summary>Tier 2: Active conversation scratchpad and locked language/topic state.</summary>
public sealed record WorkingSessionState(
    string SessionId,
    string? ActiveSpeakerId,
    string LockedLanguage,
    string? ActiveTopic,
    string CompressedSummary,
    IReadOnlyList<WorkingTurn> RecentTurns);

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

/// <summary>Tier 4: Versioned knowledge-graph triple with provenance and temporal bounds.</summary>
public sealed record SemanticTriple(
    string TripleId,
    string Subject,
    string Predicate,
    string ObjectValue,
    string? OwnerSpeakerId,
    MemoryVisibility Visibility,
    double Confidence,
    string? SourceEpisodeId,
    DateTimeOffset ValidFromUtc,
    DateTimeOffset? ValidUntilUtc,
    float[]? Embedding = null);

/// <summary>Tier 4b: Personal RAG chunk indexed from notes, Markdown, or local docs.</summary>
public sealed record DocumentChunk(
    string ChunkId,
    string SourceLabel,
    string? OwnerSpeakerId,
    MemoryVisibility Visibility,
    string Content,
    DateTimeOffset IndexedAtUtc,
    float[]? Embedding = null);

/// <summary>Tier 5: Learned routine, spoken macro, or tool recipe.</summary>
public sealed record ProceduralSkill(
    string SkillId,
    string TriggerPhrase,
    string? OwnerSpeakerId,
    MemoryVisibility Visibility,
    string Description,
    IReadOnlyList<string> Steps,
    int SuccessCount,
    DateTimeOffset UpdatedAtUtc);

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

public sealed record MemoryRecallQuery(
    string QueryText,
    SpeakerIdentity Speaker,
    string Language,
    int MaxEpisodes = 6,
    int MaxTriples = 8,
    int MaxSkills = 3,
    float[]? QueryEmbedding = null);

public sealed record MemoryRecallResult(
    IReadOnlyList<EpisodicRecord> Episodes,
    IReadOnlyList<SemanticTriple> Facts,
    IReadOnlyList<ProceduralSkill> Skills,
    IReadOnlyList<ProspectiveIntention> DueIntentions);
