namespace Aiona.Core.Domain;

/// <summary>Completed Brain turn output ready for TTS playback and memory archiving.</summary>
public sealed record TurnResponse(
    string TurnId,
    string ReplyText,
    string Language,
    string ModelId,
    IReadOnlyList<string> ToolCallsExecuted,
    long DurationMs,
    bool Cancelled = false);
