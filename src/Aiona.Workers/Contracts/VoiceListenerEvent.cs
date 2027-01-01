namespace Aiona.Workers.Contracts;

public sealed record VoiceListenerEvent(
    VoiceListenerEventKind Kind,
    DateTimeOffset OccurredAtUtc,
    WakewordDetectionEvent? Wakeword = null,
    SttTranscriptEvent? Transcript = null,
    string? Mode = null,
    string? Reason = null);
