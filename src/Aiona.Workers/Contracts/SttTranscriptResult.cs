namespace Aiona.Workers.Contracts;

public sealed record SttTranscriptResult(
    string Text,
    string DetectedLanguage,
    double Confidence,
    long DurationMs);
