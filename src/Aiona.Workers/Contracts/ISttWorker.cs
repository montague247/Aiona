namespace Aiona.Workers.Contracts;

public interface ISttWorker
{
    Task<SttTranscriptResult> TranscribeAsync(ReadOnlyMemory<float> pcm16k, string? languageHint = null, CancellationToken cancellationToken = default);
}
