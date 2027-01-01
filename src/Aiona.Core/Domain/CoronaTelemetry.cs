namespace Aiona.Core.Domain;

/// <summary>Real-time audio output telemetry rendered by Web/PySide6 Corona visualizers.</summary>
public sealed record CoronaTelemetry(
    double OutputLevel,
    double OutputDbfs,
    float[] FftBands,
    bool Speaking);
