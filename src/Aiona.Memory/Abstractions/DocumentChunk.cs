namespace Aiona.Memory.Abstractions;

/// <summary>Tier 4b: Personal RAG chunk indexed from notes, Markdown, or local docs.</summary>
public sealed record DocumentChunk(
    string ChunkId,
    string SourceLabel,
    string? OwnerSpeakerId,
    MemoryVisibility Visibility,
    string Content,
    DateTimeOffset IndexedAtUtc,
    float[]? Embedding = null);
