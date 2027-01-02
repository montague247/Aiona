using System.Net;
using System.Text;
using Aiona.Workers.Runtime;

namespace Aiona.Tests;

public sealed class OpenAiSttWorkerTests
{
    [Theory]
    [InlineData("gpt-transcribe", true, "gpt-transcribe")]
    [InlineData("gpt-4o-transcribe", true, "gpt-4o-transcribe")]
    [InlineData("gpt-4o-mini-transcribe", true, "gpt-4o-mini-transcribe")]
    [InlineData("whisper-1", true, "whisper-1")]
    [InlineData("openai:gpt-transcribe", true, "gpt-transcribe")]
    [InlineData("openai/whisper-1", true, "whisper-1")]
    [InlineData("whisper-base", false, "whisper-base")]
    [InlineData("whisper-large-v3", false, "whisper-large-v3")]
    [InlineData("qwen3-asr-0.6b", false, "qwen3-asr-0.6b")]
    [InlineData("parakeet-tdt-0.6b-v3", false, "parakeet-tdt-0.6b-v3")]
    public void ModelDetectionAndNormalization_WorkAsExpected(
        string input,
        bool expectedOpenAi,
        string expectedNormalized)
    {
        Assert.Equal(expectedOpenAi, OpenAiSttWorker.IsOpenAiSttModel(input));
        Assert.Equal(expectedNormalized, OpenAiSttWorker.NormalizeModelId(input));
    }

    [Fact]
    public void PcmWavEncoder_RoundTripsPcm16MonoSamples()
    {
        var samples = new float[160];
        for (var i = 0; i < samples.Length; i++)
        {
            samples[i] = MathF.Sin(2.0f * MathF.PI * 440.0f * i / 16000.0f) * 0.5f;
        }

        var wav = PcmWavEncoder.EncodePcm16MonoWav(samples, 16000);
        Assert.Equal("RIFF", Encoding.ASCII.GetString(wav, 0, 4));
        Assert.Equal("WAVE", Encoding.ASCII.GetString(wav, 8, 4));

        var ok = PcmWavEncoder.TryDecodePcm16Wav(wav, out var decoded, out var sampleRate, out var error);
        Assert.True(ok, error);
        Assert.Equal(16000, sampleRate);
        Assert.Equal(samples.Length, decoded.Length);
        for (var i = 0; i < samples.Length; i++)
        {
            Assert.InRange(MathF.Abs(decoded[i] - samples[i]), 0.0f, 0.001f);
        }
    }

    [Fact]
    public async Task TranscribeAsync_SendsMultipartWavAndParsesGptTranscribeResponse()
    {
        var handler = new FakeHttpMessageHandler((_, _) =>
            FakeHttpMessageHandler.JsonResponse("""{"text":"Hallo Aiona, bitte registriere mich"}"""));
        using var http = new HttpClient(handler);
        var worker = new OpenAiSttWorker(
            http,
            new OpenAiSttOptions(
                ModelId: "openai:gpt-transcribe",
                ApiKey: "test-key-123",
                BaseUrl: "https://example.invalid/v1"));

        var audio = Enumerable.Repeat(0.1f, 3200).ToArray();
        var result = await worker.TranscribeAsync(audio, languageHint: "de-DE");

        Assert.Equal(HttpMethod.Post, handler.LastMethod);
        Assert.Equal("https://example.invalid/v1/audio/transcriptions", handler.LastUri?.ToString());
        Assert.Equal("Bearer", handler.LastAuthorization?.Scheme);
        Assert.Equal("test-key-123", handler.LastAuthorization?.Parameter);

        Assert.Matches("""name="?model"?""", handler.LastRequestBodyText);
        Assert.Contains("gpt-transcribe", handler.LastRequestBodyText);
        Assert.Matches("""name="?language"?""", handler.LastRequestBodyText);
        Assert.Contains("de", handler.LastRequestBodyText);
        Assert.Matches("""name="?response_format"?""", handler.LastRequestBodyText);
        Assert.Contains("RIFF", handler.LastRequestBodyText);
        Assert.Contains("WAVE", handler.LastRequestBodyText);

        Assert.Equal("Hallo Aiona, bitte registriere mich", result.Text);
        Assert.Equal("de", result.DetectedLanguage);
        Assert.Equal(1.0, result.Confidence);
        Assert.Equal(200, result.DurationMs);
    }

    [Fact]
    public async Task TranscribeAsync_UsesVerboseJsonForWhisper1()
    {
        var handler = new FakeHttpMessageHandler((_, _) =>
            FakeHttpMessageHandler.JsonResponse("""{"text":"Good morning","language":"english","duration":1.45}"""));
        using var http = new HttpClient(handler);
        var worker = new OpenAiSttWorker(
            http,
            new OpenAiSttOptions(
                ModelId: "whisper-1",
                ApiKey: "test-key-456",
                BaseUrl: "https://example.invalid/v1"));

        var audio = Enumerable.Repeat(0.05f, 1600).ToArray();
        var result = await worker.TranscribeAsync(audio);

        Assert.Contains("verbose_json", handler.LastRequestBodyText);
        Assert.Equal("Good morning", result.Text);
        Assert.Equal("english", result.DetectedLanguage);
        Assert.Equal(1450, result.DurationMs);
    }

    [Fact]
    public async Task TranscribeAsync_ThrowsOnMissingApiKeyOrHttpError()
    {
        const string missingEnv = "AIONA_MISSING_OPENAI_STT_TEST_KEY";
        Environment.SetEnvironmentVariable(missingEnv, null);

        var handler = new FakeHttpMessageHandler((_, _) =>
            FakeHttpMessageHandler.JsonResponse("""{"error":{"message":"invalid_api_key"}}""", HttpStatusCode.Unauthorized));
        using var http = new HttpClient(handler);

        var missingKeyWorker = new OpenAiSttWorker(
            http,
            new OpenAiSttOptions(ModelId: "gpt-transcribe", ApiKeyEnvVar: missingEnv));

        await Assert.ThrowsAsync<InvalidOperationException>(() =>
            missingKeyWorker.TranscribeAsync(new float[160]));

        var failingHttpWorker = new OpenAiSttWorker(
            http,
            new OpenAiSttOptions(ModelId: "gpt-transcribe", ApiKey: "bad-key", BaseUrl: "https://example.invalid/v1"));

        var ex = await Assert.ThrowsAsync<HttpRequestException>(() =>
            failingHttpWorker.TranscribeAsync(new float[160]));
        Assert.Equal(HttpStatusCode.Unauthorized, ex.StatusCode);
    }
}
