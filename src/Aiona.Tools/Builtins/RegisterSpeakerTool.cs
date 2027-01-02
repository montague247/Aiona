using System.Text;
using System.Text.Json;
using Aiona.Core.Domain;
using Aiona.Tools.Abstractions;

namespace Aiona.Tools.Builtins;

/// <summary>First built-in speaker enrollment tool assigning a unique speaker_id, prompting for name, and supporting multi-language enrollment.</summary>
public sealed class RegisterSpeakerTool : IAionaTool
{
    private readonly RegisterSpeakerToolOptions _options;
    private readonly ISpeakerEnrollmentExecutor? _enrollmentExecutor;
    private readonly object _gate = new();
    private readonly HashSet<string> _issuedIds = new(StringComparer.OrdinalIgnoreCase);

    public RegisterSpeakerTool(
        RegisterSpeakerToolOptions? options = null,
        ISpeakerEnrollmentExecutor? enrollmentExecutor = null)
    {
        _options = options ?? new RegisterSpeakerToolOptions();
        _enrollmentExecutor = enrollmentExecutor;
    }

    public ToolDescriptor Descriptor { get; } = new(
        Name: "aiona.speaker.register",
        Description: "Register a speaker voice profile for identification with a unique speaker_id, prompting for the speaker's name in the requested language (en, de, fr, es).",
        RiskTier: ToolRiskTier.Tier0ReadOnly,
        ParametersSchemaJson: """{"type":"object","properties":{"name":{"type":"string","description":"Speaker display name. If omitted, the tool asks for the name in the active language."},"speaker_id":{"type":"string","description":"Optional unique speaker_id; generated automatically if omitted."},"language":{"type":"string","description":"Preferred language code (e.g. en, de, fr, es)."},"audio_files":{"type":"array","items":{"type":"string"},"description":"Optional 16 kHz WAV file paths for direct non-interactive enrollment."},"capture_live":{"type":"boolean","description":"Set true to run live microphone enrollment immediately."},"samples":{"type":"integer","description":"Number of calibration voice samples requested (default 4)."}}}""",
        TtsFormattingHint: "Speak the prompt_text or registration confirmation naturally in the resolved language.");

    public async Task<ToolResult> ExecuteAsync(
        string argumentsJson,
        ToolExecutionContext context,
        CancellationToken cancellationToken = default)
    {
        string? rawName = null;
        string? requestedSpeakerId = null;
        string? rawLanguage = null;
        bool captureLive = false;
        int samples = _options.DefaultSampleCount;
        var audioFiles = new List<string>();

        using (var doc = JsonDocument.Parse(string.IsNullOrWhiteSpace(argumentsJson) ? "{}" : argumentsJson))
        {
            var root = doc.RootElement;
            rawName = SpeakerProfileCatalog.ReadOptionalString(root, "name");
            requestedSpeakerId = SpeakerProfileCatalog.ReadOptionalString(root, "speaker_id")
                                 ?? SpeakerProfileCatalog.ReadOptionalString(root, "speakerId");
            rawLanguage = SpeakerProfileCatalog.ReadOptionalString(root, "language");
            if (SpeakerProfileCatalog.TryGetPropertyIgnoreCase(root, "capture_live", out var capEl)
                && capEl.ValueKind is JsonValueKind.True or JsonValueKind.False)
            {
                captureLive = capEl.GetBoolean();
            }

            if (SpeakerProfileCatalog.TryGetPropertyIgnoreCase(root, "samples", out var sampEl)
                && sampEl.ValueKind == JsonValueKind.Number)
            {
                samples = Math.Clamp(sampEl.GetInt32(), 1, 10);
            }

            if (SpeakerProfileCatalog.TryGetPropertyIgnoreCase(root, "audio_files", out var filesEl)
                && filesEl.ValueKind == JsonValueKind.Array)
            {
                foreach (var item in filesEl.EnumerateArray())
                {
                    if (item.ValueKind == JsonValueKind.String)
                    {
                        var val = item.GetString();
                        if (!string.IsNullOrWhiteSpace(val))
                        {
                            audioFiles.Add(val.Trim());
                        }
                    }
                }
            }
        }

        var language = SpeakerRegistrationLocalization.NormalizeLanguage(rawLanguage, _options.DefaultLanguage);
        var strings = SpeakerRegistrationLocalization.GetStrings(language);
        var name = string.IsNullOrWhiteSpace(rawName) ? null : rawName.Trim();

        string speakerId;
        try
        {
            speakerId = ResolveUniqueSpeakerId(name, requestedSpeakerId);
        }
        catch (InvalidOperationException ex)
        {
            var conflictSummary = new RegisterSpeakerSummary(
                Status: "error",
                SpeakerId: requestedSpeakerId ?? string.Empty,
                Name: name,
                Language: language,
                NeedsName: false,
                PromptText: ex.Message,
                CalibrationPhrases: [],
                ProfilesPath: _options.ProfilesPath,
                Error: "speaker_id_conflict");
            var conflictJson = JsonSerializer.Serialize(conflictSummary, BuiltinToolsJsonContext.Default.RegisterSpeakerSummary);
            return new ToolResult(Descriptor.Name, false, conflictJson, ex.Message);
        }

        if (name is null)
        {
            var askPrompt = string.Format(strings.AskNameFormat, speakerId);
            var askSummary = new RegisterSpeakerSummary(
                Status: "awaiting_name",
                SpeakerId: speakerId,
                Name: null,
                Language: language,
                NeedsName: true,
                PromptText: askPrompt,
                CalibrationPhrases: [],
                ProfilesPath: _options.ProfilesPath);
            var askJson = JsonSerializer.Serialize(askSummary, BuiltinToolsJsonContext.Default.RegisterSpeakerSummary);
            return new ToolResult(Descriptor.Name, true, askJson, askPrompt);
        }

        if ((audioFiles.Count > 0 || captureLive) && _enrollmentExecutor is not null)
        {
            var outcome = await _enrollmentExecutor.EnrollAsync(
                new SpeakerEnrollmentRequest(
                    SpeakerId: speakerId,
                    Name: name,
                    Language: language,
                    AudioFiles: audioFiles,
                    CaptureLive: captureLive,
                    SampleCount: samples,
                    ProfilesPath: _options.ProfilesPath,
                    RecordingsDirectory: _options.RecordingsDirectory),
                cancellationToken);

            if (!outcome.Succeeded)
            {
                var errMsg = outcome.Error ?? "Speaker enrollment failed.";
                var errSummary = new RegisterSpeakerSummary(
                    Status: "error",
                    SpeakerId: speakerId,
                    Name: name,
                    Language: language,
                    NeedsName: false,
                    PromptText: errMsg,
                    CalibrationPhrases: [],
                    ProfilesPath: _options.ProfilesPath,
                    Error: errMsg);
                var errJson = JsonSerializer.Serialize(errSummary, BuiltinToolsJsonContext.Default.RegisterSpeakerSummary);
                return new ToolResult(Descriptor.Name, false, errJson, errMsg);
            }

            var confirmedText = string.Format(strings.RegisteredFormat, name, outcome.SpeakerId, outcome.SampleCount);
            var doneSummary = new RegisterSpeakerSummary(
                Status: "registered",
                SpeakerId: outcome.SpeakerId,
                Name: name,
                Language: language,
                NeedsName: false,
                PromptText: confirmedText,
                CalibrationPhrases: [],
                SampleCount: outcome.SampleCount,
                ProfilesPath: outcome.ProfilesPath);
            var doneJson = JsonSerializer.Serialize(doneSummary, BuiltinToolsJsonContext.Default.RegisterSpeakerSummary);
            return new ToolResult(Descriptor.Name, true, doneJson, confirmedText);
        }

        var phrases = SpeakerRegistrationLocalization.SelectCalibrationPhrases(language, samples);
        var intro = string.Format(strings.CalibrationIntroFormat, name, speakerId);
        var guidePrompt = $"{intro} \"{phrases[0]}\"";
        var guideSummary = new RegisterSpeakerSummary(
            Status: "awaiting_samples",
            SpeakerId: speakerId,
            Name: name,
            Language: language,
            NeedsName: false,
            PromptText: guidePrompt,
            CalibrationPhrases: phrases,
            SampleCount: phrases.Count,
            ProfilesPath: _options.ProfilesPath);
        var guideJson = JsonSerializer.Serialize(guideSummary, BuiltinToolsJsonContext.Default.RegisterSpeakerSummary);
        return new ToolResult(Descriptor.Name, true, guideJson, guidePrompt);
    }

    private string ResolveUniqueSpeakerId(string? name, string? requestedSpeakerId)
    {
        var persisted = SpeakerProfileCatalog.LoadSpeakerIds(_options.ProfilesPath);
        lock (_gate)
        {
            if (!string.IsNullOrWhiteSpace(requestedSpeakerId))
            {
                var sanitized = SpeakerProfileCatalog.SlugifyId(requestedSpeakerId);
                if (persisted.Contains(sanitized))
                {
                    throw new InvalidOperationException(
                        string.Format(
                            SpeakerRegistrationLocalization.GetStrings(_options.DefaultLanguage).DuplicateIdFormat,
                            sanitized));
                }

                _issuedIds.Add(sanitized);
                return sanitized;
            }

            var prefix = string.IsNullOrWhiteSpace(name) ? "spk" : $"spk_{SpeakerProfileCatalog.SlugifyId(name)}";
            while (true)
            {
                var candidate = $"{prefix}_{Guid.NewGuid().ToString("N")[..6]}";
                if (!persisted.Contains(candidate) && _issuedIds.Add(candidate))
                {
                    return candidate;
                }
            }
        }
    }
}
