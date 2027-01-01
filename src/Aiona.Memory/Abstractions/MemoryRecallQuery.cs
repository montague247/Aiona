using Aiona.Core.Domain;

namespace Aiona.Memory.Abstractions;

public sealed record MemoryRecallQuery(
    string QueryText,
    SpeakerIdentity Speaker,
    string Language,
    int MaxEpisodes = 6,
    int MaxTriples = 8,
    int MaxSkills = 3,
    float[]? QueryEmbedding = null);
