using Aiona.Core.Domain;

namespace Aiona.Workers.Contracts;

public sealed record WakewordDetectionEvent(
    string ModelId,
    string Phrase,
    double Score,
    string NodeId,
    string Room,
    DateTimeOffset DetectedAtUtc,
    string? AudioArchivePath = null,
    string? MetadataArchivePath = null,
    SpeakerIdentity? Speaker = null);
