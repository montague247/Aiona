using System.Diagnostics;
using System.Text.Json;
using Aiona.Workers.Contracts;
using Aiona.Workers.Json;
using Google.GenAI;
using Google.GenAI.Interactions.Models.Interactions;
using Google.GenAI.Types;
using Serilog;
using GenAiContent = Google.GenAI.Types.Content;
using GenAiType = Google.GenAI.Types.Type;

namespace Aiona.Workers.Runtime;

/// <summary>
/// NativeAOT-compatible Speech-to-Text worker powered by the official <c>Google.GenAI</c> SDK.
/// Supports multimodal Gemini models via <c>Models.GenerateContentAsync</c> and dedicated
/// transcription models (<c>gemini-transcribe-1</c>) via <c>Interactions.CreateAsync</c>.
/// </summary>
public sealed class GeminiSttWorker : ISttWorker
{
    public const string WorkerIdName = "stt-gemini";
    public const string DefaultModelId = "gemini-2.5-flash";

    private static readonly string[] ProviderPrefixes =
    [
        "google_gemini:",
        "google_gemini/",
        "google:",
        "google/",
        "gemini:",
        "gemini/",
    ];

    private static readonly HashSet<string> KnownModels = new(StringComparer.OrdinalIgnoreCase)
    {
        "gemini-transcribe-1",
        "gemini-transcribe-live-1",
        "gemini-3.5-transcribe",
        "gemini-3.1-pro-preview",
        "gemini-3.1-flash-lite-preview",
        "gemini-3.1-flash-lite",
        "gemini-3-flash-preview",
        "gemini-2.5-pro",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.5-flash-native-audio-preview-12-2025",
    };

    private static readonly Schema TranscriptionSchema = new()
    {
        Type = GenAiType.Object,
        Properties = new Dictionary<string, Schema>
        {
            ["text"] = new()
            {
                Type = GenAiType.String,
                Description = "Exact verbatim speech transcript without extra commentary.",
            },
            ["language"] = new()
            {
                Type = GenAiType.String,
                Description = "Detected primary ISO 639-1 language code such as en or de.",
            },
        },
        Required = ["text", "language"],
    };

    private readonly GeminiSttOptions _options;
    private readonly IWorkerSupervisor? _supervisor;
    private readonly ILogger _log = Log.ForContext<GeminiSttWorker>();

    public GeminiSttWorker(
        GeminiSttOptions? options = null,
        IWorkerSupervisor? supervisor = null)
    {
        _options = options ?? new GeminiSttOptions();
        _supervisor = supervisor;
    }

    public static IReadOnlyCollection<string> SupportedModels => KnownModels;

    /// <summary>
    /// Returns true when <paramref name="modelId"/> identifies a Google Gemini model.
    /// </summary>
    public static bool IsGeminiSttModel(string? modelId)
    {
        if (string.IsNullOrWhiteSpace(modelId))
        {
            return false;
        }

        var trimmed = modelId.Trim();
        foreach (var prefix in ProviderPrefixes)
        {
            if (trimmed.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }
        }

        return trimmed.StartsWith("gemini-", StringComparison.OrdinalIgnoreCase)
               || KnownModels.Contains(trimmed);
    }

    /// <summary>
    /// Strips provider prefixes such as <c>google:</c> or <c>gemini/</c>.
    /// </summary>
    public static string NormalizeModelId(string? modelId) =>
        SttModelHelper.StripProviderPrefix(modelId, DefaultModelId, ProviderPrefixes);

    /// <summary>
    /// Returns true for dedicated <c>gemini*-transcribe*</c> models that use the Interactions API.
    /// </summary>
    public static bool UsesInteractionsTranscribeApi(string? modelId)
    {
        var normalized = NormalizeModelId(modelId);
        return normalized.Contains("transcribe", StringComparison.OrdinalIgnoreCase);
    }

    public async Task<SttTranscriptResult> TranscribeAsync(
        ReadOnlyMemory<float> pcm16k,
        string? languageHint = null,
        CancellationToken cancellationToken = default)
    {
        var normalizedHint = SttModelHelper.NormalizeLanguageHint(languageHint);
        var fallbackLanguage = normalizedHint ?? "en";
        if (pcm16k.IsEmpty)
        {
            return new SttTranscriptResult(string.Empty, fallbackLanguage, 0.0, 0);
        }

        var apiKey = ResolveApiKey();
        if (string.IsNullOrWhiteSpace(apiKey))
        {
            throw new InvalidOperationException(
                $"Google Gemini STT requires an API key in environment variable '{_options.ApiKeyEnvVar}' or '{_options.SecondaryApiKeyEnvVar}'.");
        }

        var model = NormalizeModelId(_options.ModelId);
        var wavBytes = PcmWavEncoder.EncodePcm16MonoWav(pcm16k.Span, _options.SampleRate);
        var durationSeconds = (double)pcm16k.Length / Math.Max(1, _options.SampleRate);
        var durationMs = (long)Math.Round(durationSeconds * 1000.0);

        var timeoutSeconds = Math.Clamp(_options.TimeoutSeconds, 1, 600);
        var baseUrl = ResolveBaseUrl();
        HttpOptions? httpOptions = (!string.IsNullOrWhiteSpace(baseUrl)
                                    || !string.IsNullOrWhiteSpace(_options.ApiVersion)
                                    || timeoutSeconds > 0)
            ? new HttpOptions
            {
                BaseUrl = string.IsNullOrWhiteSpace(baseUrl) ? null : baseUrl,
                ApiVersion = string.IsNullOrWhiteSpace(_options.ApiVersion) ? null : _options.ApiVersion,
                Timeout = timeoutSeconds * 1000,
            }
            : null;

        ClientOptions? clientOptions = _options.HttpClientFactory is not null
            ? new ClientOptions { HttpClientFactory = _options.HttpClientFactory }
            : null;

        var client = new Client(
            enterprise: false,
            vertexAI: null,
            apiKey: apiKey,
            credential: null,
            project: null,
            location: null,
            httpOptions: httpOptions,
            clientOptions: clientOptions);

        using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        timeoutCts.CancelAfter(TimeSpan.FromSeconds(timeoutSeconds));

        var sw = Stopwatch.StartNew();
        string rawOutput;
        try
        {
            if (UsesInteractionsTranscribeApi(model))
            {
                var interactionResponse = await client.Interactions.CreateAsync(
                    new CreateModelInteraction
                    {
                        Model = model,
                        Input = new AudioContent
                        {
                            Data = Convert.ToBase64String(wavBytes),
                            MimeType = AudioContentMimeType.AudioWav,
                            Channels = 1,
                            SampleRate = _options.SampleRate,
                        },
                        SystemInstruction = BuildTranscriptionInstruction(normalizedHint, _options.Prompt),
                    },
                    cancellationToken: timeoutCts.Token).ConfigureAwait(false);
                rawOutput = interactionResponse.Interaction?.OutputText ?? string.Empty;
            }
            else
            {
                var contents = new List<GenAiContent>
                {
                    new()
                    {
                        Role = "user",
                        Parts =
                        [
                            new Part { Text = BuildTranscriptionInstruction(normalizedHint, _options.Prompt) },
                            Part.FromBytes(wavBytes, "audio/wav"),
                        ],
                    },
                };

                var config = new GenerateContentConfig
                {
                    Temperature = Math.Clamp(_options.Temperature, 0.0, 1.0),
                    ResponseMimeType = "application/json",
                    ResponseSchema = TranscriptionSchema,
                };

                var response = await client.Models.GenerateContentAsync(
                    model,
                    contents,
                    config,
                    timeoutCts.Token).ConfigureAwait(false);
                rawOutput = response.Text ?? string.Empty;
            }
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            _supervisor?.ReportStatus(
                WorkerIdName,
                WorkerState.Degraded,
                $"Gemini STT failed ({model}): {ex.Message}");
            _log.Warning(ex, "Google Gemini STT request failed for model {Model}", model);
            throw;
        }

        sw.Stop();
        var (text, detectedLanguage) = ParseTranscriptResponse(rawOutput, normalizedHint);
        var confidence = string.IsNullOrWhiteSpace(text) ? 0.0 : 1.0;

        _supervisor?.ReportStatus(
            WorkerIdName,
            WorkerState.Healthy,
            $"Transcribed via {model} in {sw.ElapsedMilliseconds} ms");

        _log.Debug(
            "Google Gemini STT transcribed {DurationMs} ms audio using {Model} in {ElapsedMs} ms (lang={Language}, chars={Length})",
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

        var primaryEnv = string.IsNullOrWhiteSpace(_options.ApiKeyEnvVar)
            ? "GEMINI_API_KEY"
            : _options.ApiKeyEnvVar.Trim();
        var primary = System.Environment.GetEnvironmentVariable(primaryEnv)?.Trim();
        if (!string.IsNullOrWhiteSpace(primary))
        {
            return primary;
        }

        var secondaryEnv = string.IsNullOrWhiteSpace(_options.SecondaryApiKeyEnvVar)
            ? "GOOGLE_API_KEY"
            : _options.SecondaryApiKeyEnvVar.Trim();
        return System.Environment.GetEnvironmentVariable(secondaryEnv)?.Trim();
    }

    private string? ResolveBaseUrl()
    {
        if (!string.IsNullOrWhiteSpace(_options.BaseUrl))
        {
            return _options.BaseUrl.Trim().TrimEnd('/');
        }

        var envName = string.IsNullOrWhiteSpace(_options.BaseUrlEnvVar)
            ? "GEMINI_BASE_URL"
            : _options.BaseUrlEnvVar.Trim();
        var envVal = System.Environment.GetEnvironmentVariable(envName);
        return string.IsNullOrWhiteSpace(envVal) ? null : envVal.Trim().TrimEnd('/');
    }

    private static string BuildTranscriptionInstruction(string? languageHint, string? customPrompt)
    {
        var baseInstruction = string.IsNullOrWhiteSpace(languageHint)
            ? "Transcribe the spoken audio verbatim. Do not translate, summarize, or add commentary."
            : $"Transcribe the spoken audio verbatim (expected language: {languageHint}). Do not translate, summarize, or add commentary.";

        return string.IsNullOrWhiteSpace(customPrompt)
            ? baseInstruction
            : $"{baseInstruction} Context: {customPrompt.Trim()}";
    }

    private static (string Text, string Language) ParseTranscriptResponse(
        string rawOutput,
        string? normalizedHint)
    {
        var trimmed = (rawOutput ?? string.Empty).Trim();
        if (trimmed.StartsWith('{'))
        {
            try
            {
                var parsed = JsonSerializer.Deserialize(
                    trimmed,
                    AionaWorkersJsonContext.Default.GeminiSttTranscriptPayload);
                var text = (parsed?.Text ?? string.Empty).Trim();
                var lang = SttModelHelper.NormalizeLanguageHint(parsed?.Language)
                           ?? normalizedHint
                           ?? "unknown";
                return (text, lang);
            }
            catch (JsonException)
            {
                // Fall back to plain-text output below if the model ignored JSON formatting.
            }
        }

        return (trimmed, normalizedHint ?? "unknown");
    }
}
