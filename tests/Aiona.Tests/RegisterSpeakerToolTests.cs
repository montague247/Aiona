using System.Text.Json;
using Aiona.Core.Domain;
using Aiona.Tools.Abstractions;
using Aiona.Tools.Builtins;
using Aiona.Tools.Policy;
using Aiona.Tools.Registry;

namespace Aiona.Tests;

public sealed class RegisterSpeakerToolTests
{
    private sealed class FakeSpeakerEnrollmentExecutor : ISpeakerEnrollmentExecutor
    {
        public SpeakerEnrollmentRequest? LastRequest { get; private set; }

        public Task<SpeakerEnrollmentOutcome> EnrollAsync(
            SpeakerEnrollmentRequest request,
            CancellationToken cancellationToken = default)
        {
            LastRequest = request;
            var count = request.AudioFiles.Count > 0 ? request.AudioFiles.Count : request.SampleCount;
            return Task.FromResult(new SpeakerEnrollmentOutcome(true, request.SpeakerId, count, request.ProfilesPath));
        }
    }

    [Fact]
    public async Task RegisterSpeakerTool_AsksForName_InMultipleLanguages_AndAssignsUniqueSpeakerIds()
    {
        var tmp = Path.Combine(Path.GetTempPath(), $"aiona_reg_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmp);
        try
        {
            var tool = new RegisterSpeakerTool(new RegisterSpeakerToolOptions(
                ProfilesPath: Path.Combine(tmp, "profiles.json"),
                RecordingsDirectory: Path.Combine(tmp, "recordings")));
            var registry = new AionaToolRegistry(new SpeakerToolPolicyEvaluator());
            registry.Register(tool);

            var guestCtx = new ToolExecutionContext("t1", "s1", "desk", SpeakerIdentity.AnonymousGuest());

            var enRes = await registry.ExecuteAsync("aiona.speaker.register", """{"language":"en"}""", guestCtx);
            Assert.True(enRes.Succeeded);
            Assert.Contains("What is your name?", enRes.SpokenHint, StringComparison.Ordinal);
            var enSummary = JsonSerializer.Deserialize<RegisterSpeakerSummary>(enRes.SummaryJson);
            Assert.NotNull(enSummary);
            Assert.Equal("awaiting_name", enSummary!.Status);
            Assert.True(enSummary.NeedsName);
            Assert.Equal("en", enSummary.Language);
            Assert.StartsWith("spk_", enSummary.SpeakerId, StringComparison.Ordinal);

            var deRes = await registry.ExecuteAsync("aiona.speaker.register", """{"language":"de-DE"}""", guestCtx);
            Assert.True(deRes.Succeeded);
            Assert.Contains("Wie heißt du?", deRes.SpokenHint, StringComparison.Ordinal);
            var deSummary = JsonSerializer.Deserialize<RegisterSpeakerSummary>(deRes.SummaryJson);
            Assert.NotNull(deSummary);
            Assert.Equal("awaiting_name", deSummary!.Status);
            Assert.True(deSummary.NeedsName);
            Assert.Equal("de", deSummary.Language);
            Assert.NotEqual(enSummary.SpeakerId, deSummary.SpeakerId);
        }
        finally
        {
            Directory.Delete(tmp, recursive: true);
        }
    }

    [Fact]
    public async Task RegisterSpeakerTool_ProvidesLocalizedCalibrationPhrases_AndRejectsDuplicateIds()
    {
        var tmp = Path.Combine(Path.GetTempPath(), $"aiona_reg_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmp);
        try
        {
            var profilesPath = Path.Combine(tmp, "profiles.json");
            await File.WriteAllTextAsync(
                profilesPath,
                """{"version":1,"speakers":{"Dirk":{"speaker_id":"spk_dirk_001","samples":[],"embeddings":{}}}}""");

            var tool = new RegisterSpeakerTool(new RegisterSpeakerToolOptions(ProfilesPath: profilesPath));
            var guestCtx = new ToolExecutionContext("t2", "s1", "desk", SpeakerIdentity.AnonymousGuest());

            var deGuide = await tool.ExecuteAsync("""{"name":"Anna","language":"de","samples":3}""", guestCtx);
            Assert.True(deGuide.Succeeded);
            var deSummary = JsonSerializer.Deserialize<RegisterSpeakerSummary>(deGuide.SummaryJson);
            Assert.NotNull(deSummary);
            Assert.Equal("awaiting_samples", deSummary!.Status);
            Assert.False(deSummary.NeedsName);
            Assert.Equal("Anna", deSummary.Name);
            Assert.Equal("de", deSummary.Language);
            Assert.StartsWith("spk_anna_", deSummary.SpeakerId, StringComparison.Ordinal);
            Assert.Equal(3, deSummary.CalibrationPhrases.Count);
            Assert.Contains("Hallo Aiona", deSummary.CalibrationPhrases[0], StringComparison.Ordinal);

            var conflict = await tool.ExecuteAsync("""{"name":"Other","speaker_id":"spk_dirk_001","language":"en"}""", guestCtx);
            Assert.False(conflict.Succeeded);
            var conflictSummary = JsonSerializer.Deserialize<RegisterSpeakerSummary>(conflict.SummaryJson);
            Assert.NotNull(conflictSummary);
            Assert.Equal("speaker_id_conflict", conflictSummary!.Error);
        }
        finally
        {
            Directory.Delete(tmp, recursive: true);
        }
    }

    [Fact]
    public async Task RegisterSpeakerTool_ExecutesEnrollmentWithExecutor_AndConfirmsInTargetLanguage()
    {
        var tmp = Path.Combine(Path.GetTempPath(), $"aiona_reg_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmp);
        try
        {
            var fake = new FakeSpeakerEnrollmentExecutor();
            var tool = new RegisterSpeakerTool(
                new RegisterSpeakerToolOptions(
                    ProfilesPath: Path.Combine(tmp, "profiles.json"),
                    RecordingsDirectory: Path.Combine(tmp, "recordings")),
                fake);
            var ctx = new ToolExecutionContext("t3", "s1", "desk", SpeakerIdentity.AnonymousGuest());

            var res = await tool.ExecuteAsync(
                """{"name":"Dirk","speaker_id":"spk_dirk_live","language":"de","audio_files":["a.wav","b.wav"]}""",
                ctx);

            Assert.True(res.Succeeded);
            Assert.NotNull(fake.LastRequest);
            Assert.Equal("spk_dirk_live", fake.LastRequest!.SpeakerId);
            Assert.Equal("Dirk", fake.LastRequest.Name);
            Assert.Equal("de", fake.LastRequest.Language);
            Assert.Equal(["a.wav", "b.wav"], fake.LastRequest.AudioFiles);

            var summary = JsonSerializer.Deserialize<RegisterSpeakerSummary>(res.SummaryJson);
            Assert.NotNull(summary);
            Assert.Equal("registered", summary!.Status);
            Assert.Equal("spk_dirk_live", summary.SpeakerId);
            Assert.Equal(2, summary.SampleCount);
            Assert.Contains("spk_dirk_live", res.SpokenHint, StringComparison.Ordinal);
            Assert.Contains("Dirk", res.SpokenHint, StringComparison.Ordinal);
        }
        finally
        {
            Directory.Delete(tmp, recursive: true);
        }
    }
}
