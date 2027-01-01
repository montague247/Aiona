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
}
