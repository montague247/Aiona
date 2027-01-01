using System.Runtime.CompilerServices;
using System.Threading.Channels;
using Aiona.Workers.Contracts;
using Serilog;

namespace Aiona.Workers.Runtime;

/// <summary>In-memory wakeword worker suitable for tests, headless hosts, and programmatic wakeword triggers.</summary>
public sealed class InMemoryWakewordWorker : IWakewordWorker, IAsyncDisposable
{
    private readonly Channel<WakewordDetectionEvent> _events = Channel.CreateBounded<WakewordDetectionEvent>(
        new BoundedChannelOptions(32) { FullMode = BoundedChannelFullMode.DropOldest });
    private readonly ILogger _log = Log.ForContext<InMemoryWakewordWorker>();

    public string ActiveModel { get; private set; }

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

    public ValueTask TriggerAsync(WakewordDetectionEvent detection, CancellationToken cancellationToken = default) =>
        _events.Writer.WriteAsync(detection, cancellationToken);

    public async IAsyncEnumerable<WakewordDetectionEvent> StreamActivationsAsync(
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
