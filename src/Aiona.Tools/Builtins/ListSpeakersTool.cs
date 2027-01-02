using System.Text.Json;
using Aiona.Core.Domain;
using Aiona.Tools.Abstractions;

namespace Aiona.Tools.Builtins;

/// <summary>Built-in read-only tool listing registered speaker voice profiles in the requested language.</summary>
public sealed class ListSpeakersTool : IAionaTool
{
    private readonly RegisterSpeakerToolOptions _options;

    public ListSpeakersTool(RegisterSpeakerToolOptions? options = null)
    {
        _options = options ?? new RegisterSpeakerToolOptions();
    }

    public ToolDescriptor Descriptor { get; } = new(
        Name: "aiona.speaker.list",
        Description: "List all registered speaker voice profiles (name, speaker_id, language, sample count) in the requested language (en, de, fr, es).",
        RiskTier: ToolRiskTier.Tier0ReadOnly,
        ParametersSchemaJson: """{"type":"object","properties":{"language":{"type":"string","description":"Preferred response language code (e.g. en, de)."}}}""",
        TtsFormattingHint: "Read the registered speaker names cleanly in the requested language.");

    public Task<ToolResult> ExecuteAsync(
        string argumentsJson,
        ToolExecutionContext context,
        CancellationToken cancellationToken = default)
    {
        string? rawLanguage = null;
        using (var doc = JsonDocument.Parse(string.IsNullOrWhiteSpace(argumentsJson) ? "{}" : argumentsJson))
        {
            rawLanguage = SpeakerProfileCatalog.ReadOptionalString(doc.RootElement, "language");
        }

        var language = SpeakerRegistrationLocalization.NormalizeLanguage(rawLanguage, _options.DefaultLanguage);
        var speakers = SpeakerProfileCatalog.LoadProfiles(_options.ProfilesPath);
        var promptText = SpeakerRegistrationLocalization.FormatSpeakerList(language, speakers);

        var summary = new ListSpeakersSummary(
            Count: speakers.Count,
            Language: language,
            ProfilesPath: _options.ProfilesPath,
            PromptText: promptText,
            Speakers: speakers);
        var summaryJson = JsonSerializer.Serialize(summary, BuiltinToolsJsonContext.Default.ListSpeakersSummary);
        return Task.FromResult(new ToolResult(Descriptor.Name, true, summaryJson, promptText));
    }
}
