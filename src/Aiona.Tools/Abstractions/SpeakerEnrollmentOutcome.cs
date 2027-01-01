namespace Aiona.Tools.Abstractions;

public sealed record SpeakerEnrollmentOutcome(
    bool Succeeded,
    string SpeakerId,
    int SampleCount,
    string ProfilesPath,
    string? Error = null);
