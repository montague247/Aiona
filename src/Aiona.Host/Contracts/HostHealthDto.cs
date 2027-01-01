namespace Aiona.Host;

public sealed record HostHealthDto(
    string Status,
    string Platform,
    string Architecture,
    bool IsRaspberryPi,
    int ToolsCount,
    int WorkersCount);
