using Aiona.Core.Domain;

namespace Aiona.Workers.Contracts;

public sealed record SttTranscriptEvent(
    string Text,
    string DetectedLanguage,
    long DurationMs,
    long InferenceMs,
    string NodeId,
    string Room,
    DateTimeOffset CapturedAtUtc,
    SpeakerIdentity? Speaker = null,
    string? AudioArchivePath = null,
    string? MetadataArchivePath = null);
