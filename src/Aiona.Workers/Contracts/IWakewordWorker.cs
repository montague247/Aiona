using System.Runtime.CompilerServices;

namespace Aiona.Workers.Contracts;

public interface IWakewordWorker
{
    Task LoadModelAsync(string modelNameOrStem, CancellationToken cancellationToken = default);
    Task ResetAsync(CancellationToken cancellationToken = default);
    IAsyncEnumerable<WakewordDetectionEvent> StreamActivationsAsync(CancellationToken cancellationToken = default);
}
