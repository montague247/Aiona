namespace Aiona.Tools.Abstractions;

public interface ISpeakerEnrollmentExecutor
{
    Task<SpeakerEnrollmentOutcome> EnrollAsync(
        SpeakerEnrollmentRequest request,
        CancellationToken cancellationToken = default);
}
