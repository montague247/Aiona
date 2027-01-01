using Aiona.Core.Domain;
using Aiona.Workers.Contracts;

namespace Aiona.Host;

internal interface IVoiceTranscriptHandler
{
    Task<TurnResponse?> HandleTranscriptAsync(
        SttTranscriptEvent transcript,
        CancellationToken cancellationToken = default);
}
