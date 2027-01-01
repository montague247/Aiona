namespace Aiona.Memory.Abstractions;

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
