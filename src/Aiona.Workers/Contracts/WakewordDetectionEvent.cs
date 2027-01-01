namespace Aiona.Workers.Contracts;

public sealed record WakewordDetectionEvent(
    string ModelId,
    string Phrase,
    double Score,
    string NodeId,
    string Room,
    DateTimeOffset DetectedAtUtc);
