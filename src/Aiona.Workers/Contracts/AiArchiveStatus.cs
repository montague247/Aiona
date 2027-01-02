namespace Aiona.Workers.Contracts;

/// <summary>Runtime status snapshot of the AI metadata archive store.</summary>
public sealed record AiArchiveStatus(
    bool Active,
    string Environment,
    bool? ConfiguredEnabled,
    string ArchiveDirectory,
    bool CaptureTurns,
    bool CaptureTts,
    bool IncludeSystemPrompt,
    bool IncludeThinking,
    int MaxRetentionDays,
    int EntryCount,
    long TotalBytes);
