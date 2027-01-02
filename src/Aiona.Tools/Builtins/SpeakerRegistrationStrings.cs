namespace Aiona.Tools.Builtins;

internal sealed record SpeakerRegistrationStrings(
    string AskNameFormat,
    string CalibrationIntroFormat,
    string RegisteredFormat,
    string DuplicateIdFormat,
    string NoSpeakersRegistered,
    string ListSpeakersSingleFormat,
    string ListSpeakersMultipleFormat,
    string SampleSingular,
    string SamplePlural,
    IReadOnlyList<string> CalibrationPhrases);
