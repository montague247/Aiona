namespace Aiona.Tools.Abstractions;

public sealed record SpeakerEnrollmentRequest(
    string SpeakerId,
    string Name,
    string Language,
    IReadOnlyList<string> AudioFiles,
    bool CaptureLive,
    int SampleCount,
    string ProfilesPath,
    string RecordingsDirectory);
