using Aiona.Core.Domain;
using Aiona.Tools.Abstractions;
using Aiona.Tools.Builtins;
using Aiona.Tools.Policy;
using Aiona.Tools.Registry;

namespace Aiona.Tests;

public sealed class SpeakerRegistrationIntentParserTests
{
    [Fact]
    public void TryMatchStartIntent_RecognizesEnglishAndGermanTriggers()
    {
        var enAsk = SpeakerRegistrationIntentParser.TryMatchStartIntent("Please register a speaker", "en");
        Assert.NotNull(enAsk);
        Assert.Equal("en", enAsk!.Language);
        Assert.Null(enAsk.SpeakerName);

        var deAsk = SpeakerRegistrationIntentParser.TryMatchStartIntent("Kannst du bitte meine Stimme registrieren?", "de");
        Assert.NotNull(deAsk);
        Assert.Equal("de", deAsk!.Language);
        Assert.Null(deAsk.SpeakerName);

        var enWithName = SpeakerRegistrationIntentParser.TryMatchStartIntent("Register my voice as Anna", "en");
        Assert.NotNull(enWithName);
        Assert.Equal("en", enWithName!.Language);
        Assert.Equal("Anna", enWithName.SpeakerName);

        var deWithName = SpeakerRegistrationIntentParser.TryMatchStartIntent("Registriere mich als Dirk", "de");
        Assert.NotNull(deWithName);
        Assert.Equal("de", deWithName!.Language);
        Assert.Equal("Dirk", deWithName.SpeakerName);

        Assert.Null(SpeakerRegistrationIntentParser.TryMatchStartIntent("What is the weather tomorrow?", "en"));
        Assert.Null(SpeakerRegistrationIntentParser.TryMatchStartIntent("Wie spät ist es?", "de"));
    }

    [Fact]
    public async Task FollowUpNameExtraction_DrivesMultiTurnRegisterSpeakerToolExecution()
    {
        var tmp = Path.Combine(Path.GetTempPath(), $"aiona_intent_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmp);
        try
        {
            var registry = new AionaToolRegistry(new SpeakerToolPolicyEvaluator());
            registry.Register(new RegisterSpeakerTool(new RegisterSpeakerToolOptions(
                ProfilesPath: Path.Combine(tmp, "profiles.json"),
                RecordingsDirectory: Path.Combine(tmp, "recordings"))));

            var startIntent = SpeakerRegistrationIntentParser.TryMatchStartIntent("Stimme registrieren", "de");
            Assert.NotNull(startIntent);

            var ctx = new ToolExecutionContext("t1", "s1", "desk", SpeakerIdentity.AnonymousGuest());
            var step1 = await registry.ExecuteAsync("aiona.speaker.register", """{"language":"de"}""", ctx);
            Assert.True(step1.Succeeded);
            Assert.Contains("Wie heißt du?", step1.SpokenHint, StringComparison.Ordinal);

            Assert.True(SpeakerRegistrationIntentParser.TryExtractFollowUpName("Mein Name ist Lukas.", out var name, out var isCancel));
            Assert.False(isCancel);
            Assert.Equal("Lukas", name);

            var step2 = await registry.ExecuteAsync("aiona.speaker.register", $$"""{"name":"{{name}}","language":"{{startIntent!.Language}}"}""", ctx);
            Assert.True(step2.Succeeded);
            Assert.Contains("Lukas", step2.SpokenHint, StringComparison.Ordinal);
            Assert.Contains("Hallo Aiona", step2.SpokenHint, StringComparison.Ordinal);

            Assert.True(SpeakerRegistrationIntentParser.TryExtractFollowUpName("Abbrechen", out _, out var cancelled));
            Assert.True(cancelled);
        }
        finally
        {
            Directory.Delete(tmp, recursive: true);
        }
    }

    [Fact]
    public async Task ListSpeakersToolAndIntentParser_WorkInEnglishAndGerman()
    {
        var enList = SpeakerRegistrationIntentParser.TryMatchListIntent("Who is registered right now?", "en");
        Assert.NotNull(enList);
        Assert.Equal("en", enList!.Language);

        var deList = SpeakerRegistrationIntentParser.TryMatchListIntent("Welche Benutzer sind registriert?", "de");
        Assert.NotNull(deList);
        Assert.Equal("de", deList!.Language);

        Assert.Null(SpeakerRegistrationIntentParser.TryMatchListIntent("Tell me a joke", "en"));

        var tmp = Path.Combine(Path.GetTempPath(), $"aiona_list_spk_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmp);
        try
        {
            var profilesPath = Path.Combine(tmp, "profiles.json");
            var registry = new AionaToolRegistry(new SpeakerToolPolicyEvaluator());
            registry.Register(new ListSpeakersTool(new RegisterSpeakerToolOptions(ProfilesPath: profilesPath)));

            var ctx = new ToolExecutionContext("t1", "s1", "desk", SpeakerIdentity.AnonymousGuest());
            var emptyEn = await registry.ExecuteAsync("aiona.speaker.list", """{"language":"en"}""", ctx);
            Assert.True(emptyEn.Succeeded);
            Assert.Contains("no registered speakers", emptyEn.SpokenHint, StringComparison.OrdinalIgnoreCase);

            var emptyDe = await registry.ExecuteAsync("aiona.speaker.list", """{"language":"de"}""", ctx);
            Assert.True(emptyDe.Succeeded);
            Assert.Contains("keine Sprecher registriert", emptyDe.SpokenHint, StringComparison.OrdinalIgnoreCase);

            await File.WriteAllTextAsync(profilesPath, """
            {
              "version": 1,
              "speakers": {
                "Dirk": { "speaker_id": "spk_dirk_01", "language": "de", "samples": [{}, {}] },
                "Anna": { "speaker_id": "spk_anna_02", "language": "en", "samples": [{}] }
              }
            }
            """);

            var populatedEn = await registry.ExecuteAsync("aiona.speaker.list", """{"language":"en"}""", ctx);
            Assert.True(populatedEn.Succeeded);
            Assert.Contains("2 registered speakers", populatedEn.SpokenHint, StringComparison.Ordinal);
            Assert.Contains("Anna (spk_anna_02, 1 sample)", populatedEn.SpokenHint, StringComparison.Ordinal);
            Assert.Contains("Dirk (spk_dirk_01, 2 samples)", populatedEn.SpokenHint, StringComparison.Ordinal);

            var populatedDe = await registry.ExecuteAsync("aiona.speaker.list", """{"language":"de"}""", ctx);
            Assert.True(populatedDe.Succeeded);
            Assert.Contains("2 Sprecher registriert", populatedDe.SpokenHint, StringComparison.Ordinal);
            Assert.Contains("Anna (spk_anna_02, 1 Sprachprobe)", populatedDe.SpokenHint, StringComparison.Ordinal);
            Assert.Contains("Dirk (spk_dirk_01, 2 Sprachproben)", populatedDe.SpokenHint, StringComparison.Ordinal);
        }
        finally
        {
            Directory.Delete(tmp, recursive: true);
        }
    }
}
