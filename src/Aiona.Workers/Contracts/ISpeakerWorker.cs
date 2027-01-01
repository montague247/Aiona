using Aiona.Core.Domain;

namespace Aiona.Workers.Contracts;

public interface ISpeakerWorker
{
    Task<SpeakerIdentity> IdentifyAsync(ReadOnlyMemory<float> pcm16k, CancellationToken cancellationToken = default);
    Task ReloadProfilesAsync(CancellationToken cancellationToken = default);
}
