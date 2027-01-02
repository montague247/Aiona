using System.Runtime.CompilerServices;
using System.Threading.Channels;
using Aiona.Core.Domain;
using Aiona.Workers.Contracts;
using Serilog;

namespace Aiona.Workers.Runtime;

/// <summary>In-memory wakeword and continuous voice worker suitable for tests, headless hosts, and API triggers.</summary>
public sealed class InMemoryWakewordWorker : IWakewordWorker, IContinuousVoiceWorker, IAsyncDisposable
{
    private readonly Channel<VoiceListenerEvent> _events = Channel.CreateBounded<VoiceListenerEvent>(
        new BoundedChannelOptions(64) { FullMode = BoundedChannelFullMode.DropOldest });
    private readonly ILogger _log = Log.ForContext<InMemoryWakewordWorker>();

    public string ActiveModel { get; private set; }
    public BrainMode ListeningMode { get; private set; } = BrainMode.Standby;
    public bool IsTtsActive { get; private set; }

    public InMemoryWakewordWorker(string initialModel = "aiona")
    {
        ActiveModel = initialModel;
    }

    public Task LoadModelAsync(string modelNameOrStem, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        ActiveModel = modelNameOrStem;
        _log.Information("In-memory wakeword worker switched model to {Model}", ActiveModel);
        return Task.CompletedTask;
    }

    public Task ResetAsync(CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        while (_events.Reader.TryRead(out _))
        {
        }

        return Task.CompletedTask;
    }

    public Task SetListeningModeAsync(BrainMode mode, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        ListeningMode = mode;
        return Task.CompletedTask;
    }

    public Task SetTtsActiveAsync(bool active, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        IsTtsActive = active;
        return Task.CompletedTask;
    }

    public ValueTask TriggerAsync(WakewordDetectionEvent detection, CancellationToken cancellationToken = default) =>
        _events.Writer.WriteAsync(
            new VoiceListenerEvent(VoiceListenerEventKind.WakewordDetected, detection.DetectedAtUtc, Wakeword: detection),
            cancellationToken);

    public ValueTask TriggerTranscriptAsync(SttTranscriptEvent transcript, CancellationToken cancellationToken = default) =>
        _events.Writer.WriteAsync(
            new VoiceListenerEvent(VoiceListenerEventKind.TranscriptReceived, transcript.CapturedAtUtc, Transcript: transcript),
            cancellationToken);

    public ValueTask TriggerSpeechActivityAsync(CancellationToken cancellationToken = default) =>
        _events.Writer.WriteAsync(
            new VoiceListenerEvent(VoiceListenerEventKind.SpeechActivity, DateTimeOffset.UtcNow),
            cancellationToken);

    public async IAsyncEnumerable<WakewordDetectionEvent> StreamActivationsAsync(
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        await foreach (var evt in _events.Reader.ReadAllAsync(cancellationToken))
        {
            if (evt.Kind == VoiceListenerEventKind.WakewordDetected && evt.Wakeword is not null)
            {
                yield return evt.Wakeword;
            }
        }
    }

    public async IAsyncEnumerable<VoiceListenerEvent> StreamVoiceEventsAsync(
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        await foreach (var evt in _events.Reader.ReadAllAsync(cancellationToken))
        {
            yield return evt;
        }
    }

    public ValueTask DisposeAsync()
    {
        _events.Writer.TryComplete();
        return ValueTask.CompletedTask;
    }
}
