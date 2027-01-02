using System.Net;
using Aiona.Workers.Runtime;
using Google.GenAI;

namespace Aiona.Tests;

public sealed class GeminiSttWorkerTests
{
    [Theory]
    [InlineData("gemini-2.5-flash", true, "gemini-2.5-flash", false)]
    [InlineData("gemini-2.5-flash-lite", true, "gemini-2.5-flash-lite", false)]
    [InlineData("gemini-3.1-pro-preview", true, "gemini-3.1-pro-preview", false)]
    [InlineData("google:gemini-2.5-flash", true, "gemini-2.5-flash", false)]
    [InlineData("gemini/gemini-2.5-pro", true, "gemini-2.5-pro", false)]
    [InlineData("gemini-transcribe-1", true, "gemini-transcribe-1", true)]
    [InlineData("google_gemini:gemini-transcribe-1", true, "gemini-transcribe-1", true)]
    [InlineData("gpt-transcribe", false, "gpt-transcribe", false)]
    [InlineData("whisper-base", false, "whisper-base", false)]
    [InlineData("whisper-large-v3", false, "whisper-large-v3", false)]
    [InlineData("qwen3-asr-1.7b", false, "qwen3-asr-1.7b", false)]
    [InlineData("parakeet-tdt-0.6b-v3", false, "parakeet-tdt-0.6b-v3", false)]
    public void ModelDetectionAndNormalization_WorkAsExpected(
        string input,
        bool expectedGemini,
        string expectedNormalized,
        bool expectedInteractions)
    {
        Assert.Equal(expectedGemini, GeminiSttWorker.IsGeminiSttModel(input));
        Assert.Equal(expectedNormalized, GeminiSttWorker.NormalizeModelId(input));
        if (expectedGemini)
        {
            Assert.Equal(expectedInteractions, GeminiSttWorker.UsesInteractionsTranscribeApi(input));
        }
    }

    [Fact]
    public async Task TranscribeAsync_CallsGenerateContentViaGoogleGenAiSdk_AndParsesStructuredJson()
    {
        string? capturedKeyHeader = null;
        var handler = new FakeHttpMessageHandler((req, _) =>
        {
            if (req.Headers.TryGetValues("x-goog-api-key", out var values))
            {
                capturedKeyHeader = values.FirstOrDefault();
            }

            return FakeHttpMessageHandler.JsonResponse(
                """{"candidates":[{"content":{"role":"model","parts":[{"text":"{\"text\":\"Hallo Aiona, bitte registriere Anna\",\"language\":\"de\"}"}]}}]}""");
        });

        using var http = new HttpClient(handler);
        var worker = new GeminiSttWorker(
            new GeminiSttOptions(
                ModelId: "google:gemini-2.5-flash",
                ApiKey: "gemini-test-key",
                BaseUrl: "https://example.invalid",
                HttpClientFactory: () => http));

        var audio = Enumerable.Repeat(0.1f, 3200).ToArray();
        var result = await worker.TranscribeAsync(audio, languageHint: "de-DE");

        Assert.Equal(HttpMethod.Post, handler.LastMethod);
        Assert.NotNull(handler.LastUri);
        Assert.Contains("/models/gemini-2.5-flash:generateContent", handler.LastUri.ToString());
        Assert.Equal("gemini-test-key", capturedKeyHeader);
        Assert.Contains("audio/wav", handler.LastRequestBodyText);
        Assert.Contains(Convert.ToBase64String(PcmWavEncoder.EncodePcm16MonoWav(audio, 16000)), handler.LastRequestBodyText);

        Assert.Equal("Hallo Aiona, bitte registriere Anna", result.Text);
        Assert.Equal("de", result.DetectedLanguage);
        Assert.Equal(1.0, result.Confidence);
        Assert.Equal(200, result.DurationMs);
    }

    [Fact]
    public async Task TranscribeAsync_CallsInteractionsApiViaSdkForGeminiTranscribe1()
    {
        var handler = new FakeHttpMessageHandler((_, _) =>
            FakeHttpMessageHandler.JsonResponse(
                """{"id":"int_123","status":"completed","steps":[{"type":"model_output","content":[{"type":"text","text":"Good morning Aiona"}]}]}"""));

        using var http = new HttpClient(handler);
        var worker = new GeminiSttWorker(
            new GeminiSttOptions(
                ModelId: "gemini-transcribe-1",
                ApiKey: "gemini-test-key",
                BaseUrl: "https://example.invalid",
                HttpClientFactory: () => http));

        var audio = Enumerable.Repeat(0.05f, 1600).ToArray();
        var result = await worker.TranscribeAsync(audio, languageHint: "en");

        Assert.Equal(HttpMethod.Post, handler.LastMethod);
        Assert.NotNull(handler.LastUri);
        Assert.Contains("/interactions", handler.LastUri.ToString());
        Assert.Contains("gemini-transcribe-1", handler.LastRequestBodyText);
        Assert.Contains("audio/wav", handler.LastRequestBodyText);

        Assert.Equal("Good morning Aiona", result.Text);
        Assert.Equal("en", result.DetectedLanguage);
        Assert.Equal(100, result.DurationMs);
    }

    [Fact]
    public async Task TranscribeAsync_ThrowsOnMissingApiKeyOrApiError()
    {
        const string missingPrimaryEnv = "AIONA_MISSING_GEMINI_PRIMARY_KEY";
        const string missingSecondaryEnv = "AIONA_MISSING_GEMINI_SECONDARY_KEY";
        Environment.SetEnvironmentVariable(missingPrimaryEnv, null);
        Environment.SetEnvironmentVariable(missingSecondaryEnv, null);

        var handler = new FakeHttpMessageHandler((_, _) =>
            FakeHttpMessageHandler.JsonResponse(
                """{"error":{"code":401,"message":"API key not valid","status":"UNAUTHENTICATED"}}""",
                HttpStatusCode.Unauthorized));
        using var http = new HttpClient(handler);

        var missingKeyWorker = new GeminiSttWorker(
            new GeminiSttOptions(
                ModelId: "gemini-2.5-flash",
                ApiKeyEnvVar: missingPrimaryEnv,
                SecondaryApiKeyEnvVar: missingSecondaryEnv,
                HttpClientFactory: () => http));

        await Assert.ThrowsAsync<InvalidOperationException>(() =>
            missingKeyWorker.TranscribeAsync(new float[160]));

        var failingWorker = new GeminiSttWorker(
            new GeminiSttOptions(
                ModelId: "gemini-2.5-flash",
                ApiKey: "bad-key",
                BaseUrl: "https://example.invalid",
                HttpClientFactory: () => http));

        await Assert.ThrowsAsync<ClientError>(() =>
            failingWorker.TranscribeAsync(new float[160]));
    }
}
