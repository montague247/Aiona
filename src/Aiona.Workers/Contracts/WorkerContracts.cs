using Aiona.Core.Domain;

namespace Aiona.Workers.Contracts;

public enum WorkerState
{
    Stopped,
    Starting,
    Healthy,
    Degraded,
    Faulted
}

public sealed record WorkerDescriptor(
    string Name,
    string PythonModule,
    string Endpoint);

public sealed record WorkerHealthStatus(
    string Name,
    WorkerState State,
    string Endpoint,
    DateTimeOffset CheckedAtUtc,
    string? Message = null);

public sealed record WakewordDetectionEvent(
    string ModelId,
    string Phrase,
    double Score,
    string NodeId,
    string Room,
    DateTimeOffset DetectedAtUtc);

public sealed record SttTranscriptResult(
    string Text,
    string DetectedLanguage,
    double Confidence,
    long DurationMs);

public sealed record TtsSpeakRequest(
    string TurnId,
    string Text,
    string VoiceSpec,
    string Language,
    double LengthScale = 1.0,
    string? ChatterboxPrompt = null,
    double Exaggeration = 0.5,
    double CfgWeight = 0.5,
    double Temperature = 0.8);

public interface IWakewordWorker
{
    Task LoadModelAsync(string modelNameOrStem, CancellationToken cancellationToken = default);
    Task ResetAsync(CancellationToken cancellationToken = default);
}

public interface ISpeakerWorker
{
    Task<SpeakerIdentity> IdentifyAsync(ReadOnlyMemory<float> pcm16k, CancellationToken cancellationToken = default);
    Task ReloadProfilesAsync(CancellationToken cancellationToken = default);
}

public interface ISttWorker
{
    Task<SttTranscriptResult> TranscribeAsync(ReadOnlyMemory<float> pcm16k, string? languageHint = null, CancellationToken cancellationToken = default);
}

public interface ITtsWorker
{
    Task SpeakAsync(TtsSpeakRequest request, Action<CoronaTelemetry>? onTelemetry = null, CancellationToken cancellationToken = default);
    Task StopAsync(CancellationToken cancellationToken = default);
}

public interface IWorkerSupervisor
{
    IReadOnlyList<WorkerDescriptor> DiscoverDefaultWorkers(string repoRoot);
    IReadOnlyList<WorkerHealthStatus> GetStatuses();
    Task StartAllAsync(CancellationToken cancellationToken = default);
    Task StopAllAsync(CancellationToken cancellationToken = default);
}
