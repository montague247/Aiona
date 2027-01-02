namespace Aiona.Workers.Contracts;

public sealed record AudioArchiveStatus(
    bool Active,
    string Environment,
    bool? ConfiguredEnabled,
    string ArchiveDirectory,
    bool CaptureWakewordMatches,
    double WakewordPreRollSeconds,
    int EntryCount,
    long TotalBytes,
    bool CaptureUtterances = true,
    bool CaptureTts = true);
