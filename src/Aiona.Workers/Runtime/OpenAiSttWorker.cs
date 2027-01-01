using System.Diagnostics;
using System.Globalization;
using System.Net.Http.Headers;
using System.Text.Json;
using Aiona.Workers.Contracts;
using Aiona.Workers.Json;
using Serilog;

namespace Aiona.Workers.Runtime;

/// <summary>
/// NativeAOT-compatible Speech-to-Text worker calling OpenAI's
/// <c>/v1/audio/transcriptions</c> REST endpoint with PCM16 WAV payloads.
/// </summary>
public sealed class OpenAiSttWorker : ISttWorker
{
    public const string WorkerIdName = "stt-openai";

    private static readonly HashSet<string> KnownModels = new(StringComparer.OrdinalIgnoreCase)
    {
        "gpt-transcribe",
        "gpt-4o-transcribe",
        "gpt-4o-mini-transcribe",
        "whisper-1",
    };

    private readonly HttpClient _http;
    private readonly OpenAiSttOptions _options;
    private readonly IWorkerSupervisor? _supervisor;
    private readonly ILogger _log = Log.ForContext<OpenAiSttWorker>();

    public OpenAiSttWorker(
        HttpClient httpClient,
        OpenAiSttOptions? options = null,
        IWorkerSupervisor? supervisor = null)
    {
        _http = httpClient ?? throw new ArgumentNullException(nameof(httpClient));
        _options = options ?? new OpenAiSttOptions();
        _supervisor = supervisor;
    }

    public static IReadOnlyCollection<string> SupportedModels => KnownModels;

    /// <summary>
    /// Returns true if <paramref name="modelId"/> identifies an OpenAI STT model
    /// (e.g. <c>gpt-transcribe</c>, <c>gpt-4o-transcribe</c>, <c>gpt-4o-mini-transcribe</c>,
    /// <c>whisper-1</c>, or <c>openai:&lt;model&gt;</c>).
    /// </summary>
    public static bool IsOpenAiSttModel(string? modelId)
    {
        if (string.IsNullOrWhiteSpace(modelId))
        {
            return false;
        }

        var trimmed = modelId.Trim();
        return trimmed.StartsWith("openai:", StringComparison.OrdinalIgnoreCase)
               || trimmed.StartsWith("openai/", StringComparison.OrdinalIgnoreCase)
               || KnownModels.Contains(trimmed);
    }

    /// <summary>
    /// Strips <c>openai:</c> or <c>openai/</c> prefixes from a configured model identifier.
    /// </summary>
    public static string NormalizeModelId(string? modelId)
    {
        if (string.IsNullOrWhiteSpace(modelId))
        {
            return "gpt-transcribe";
        }

        var trimmed = modelId.Trim();
        if (trimmed.StartsWith("openai:", StringComparison.OrdinalIgnoreCase))
        {
            trimmed = trimmed["openai:".Length..].Trim();
        }
        else if (trimmed.StartsWith("openai/", StringComparison.OrdinalIgnoreCase))
        {
            trimmed = trimmed["openai/".Length..].Trim();
        }

        return string.IsNullOrWhiteSpace(trimmed) ? "gpt-transcribe" : trimmed;
    }

    /// <summary>
    /// Selects the richest JSON response format supported by the target OpenAI model.
    /// </summary>
    public static string ResolveResponseFormat(string modelId)
    {
        var normalized = NormalizeModelId(modelId);
        return normalized.Equals("whisper-1", StringComparison.OrdinalIgnoreCase)
            ? "verbose_json"
            : "json";
    }

    public async Task<SttTranscriptResult> TranscribeAsync(
        ReadOnlyMemory<float> pcm16k,
        string? languageHint = null,
        CancellationToken cancellationToken = default)
    {
        var fallbackLanguage = NormalizeLanguageHint(languageHint) ?? "en";
        if (pcm16k.IsEmpty)
        {
            return new SttTranscriptResult(string.Empty, fallbackLanguage, 0.0, 0);
        }

        var apiKey = ResolveApiKey();
        if (string.IsNullOrWhiteSpace(apiKey))
        {
            throw new InvalidOperationException(
                $"OpenAI STT requires an API key in environment variable '{_options.ApiKeyEnvVar}'.");
        }

        var model = NormalizeModelId(_options.ModelId);
        var responseFormat = ResolveResponseFormat(model);
        var endpoint = $"{ResolveBaseUrl()}/audio/transcriptions";
        var wavBytes = PcmWavEncoder.EncodePcm16MonoWav(pcm16k.Span, _options.SampleRate);

        using var form = new MultipartFormDataContent();
        using var fileContent = new ByteArrayContent(wavBytes);
        fileContent.Headers.ContentType = new MediaTypeHeaderValue("audio/wav");
        form.Add(fileContent, "file", "utterance.wav");
        form.Add(new StringContent(model), "model");
        form.Add(new StringContent(responseFormat), "response_format");
        form.Add(
            new StringContent(Math.Clamp(_options.Temperature, 0.0, 1.0).ToString("0.###", CultureInfo.InvariantCulture)),
            "temperature");

        var normalizedHint = NormalizeLanguageHint(languageHint);
        if (!string.IsNullOrWhiteSpace(normalizedHint))
        {
            form.Add(new StringContent(normalizedHint), "language");
        }

        if (!string.IsNullOrWhiteSpace(_options.Prompt))
        {
            form.Add(new StringContent(_options.Prompt.Trim()), "prompt");
        }

        using var request = new HttpRequestMessage(HttpMethod.Post, endpoint)
        {
            Content = form,
        };
        request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", apiKey);

        using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        timeoutCts.CancelAfter(TimeSpan.FromSeconds(Math.Clamp(_options.TimeoutSeconds, 1, 600)));

        var sw = Stopwatch.StartNew();
        using var response = await _http.SendAsync(request, timeoutCts.Token).ConfigureAwait(false);
        var body = await response.Content.ReadAsStringAsync(timeoutCts.Token).ConfigureAwait(false);
        sw.Stop();

        if (!response.IsSuccessStatusCode)
        {
            var snippet = body.Length > 400 ? body[..400] : body;
            _supervisor?.ReportStatus(
                WorkerIdName,
                WorkerState.Degraded,
                $"OpenAI STT failed ({(int)response.StatusCode})");
            _log.Warning(
                "OpenAI STT request for model {Model} failed with HTTP {StatusCode}: {Body}",
                model,
                (int)response.StatusCode,
                snippet);
            throw new HttpRequestException(
                $"OpenAI STT error {(int)response.StatusCode} ({response.StatusCode}): {snippet}",
                null,
                response.StatusCode);
        }

        var parsed = JsonSerializer.Deserialize(
            body,
            AionaWorkersJsonContext.Default.OpenAiTranscriptionResponse);

        var text = (parsed?.Text ?? string.Empty).Trim();
        var detectedLanguage = NormalizeLanguageHint(parsed?.Language)
                               ?? normalizedHint
                               ?? "unknown";
        var durationSeconds = parsed?.Duration
                              ?? ((double)pcm16k.Length / Math.Max(1, _options.SampleRate));
        var durationMs = (long)Math.Round(durationSeconds * 1000.0);
        var confidence = string.IsNullOrWhiteSpace(text) ? 0.0 : 1.0;

        _supervisor?.ReportStatus(
            WorkerIdName,
            WorkerState.Healthy,
            $"Transcribed via {model} in {sw.ElapsedMilliseconds} ms");

        _log.Debug(
            "OpenAI STT transcribed {DurationMs} ms audio using {Model} in {ElapsedMs} ms (lang={Language}, chars={Length})",
            durationMs,
            model,
            sw.ElapsedMilliseconds,
            detectedLanguage,
            text.Length);

        return new SttTranscriptResult(text, detectedLanguage, confidence, durationMs);
    }

    private string? ResolveApiKey()
    {
        if (!string.IsNullOrWhiteSpace(_options.ApiKey))
        {
            return _options.ApiKey.Trim();
        }

        var envName = string.IsNullOrWhiteSpace(_options.ApiKeyEnvVar)
            ? "OPENAI_API_KEY"
            : _options.ApiKeyEnvVar.Trim();
        return Environment.GetEnvironmentVariable(envName)?.Trim();
    }

    private string ResolveBaseUrl()
    {
        var candidate = !string.IsNullOrWhiteSpace(_options.BaseUrl)
            ? _options.BaseUrl
            : (!string.IsNullOrWhiteSpace(_options.BaseUrlEnvVar)
                ? Environment.GetEnvironmentVariable(_options.BaseUrlEnvVar)
                : null);
        if (string.IsNullOrWhiteSpace(candidate))
        {
            candidate = _options.DefaultBaseUrl;
        }

        return candidate.Trim().TrimEnd('/');
    }

    private static string? NormalizeLanguageHint(string? languageHint)
    {
        if (string.IsNullOrWhiteSpace(languageHint))
        {
            return null;
        }

        var normalized = languageHint.Trim().Replace('_', '-').ToLowerInvariant();
        var dashIdx = normalized.IndexOf('-');
        return dashIdx > 0 ? normalized[..dashIdx] : normalized;
    }
}
