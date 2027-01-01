namespace Aiona.Workers.Runtime;

/// <summary>
/// Configuration for <see cref="GeminiSttWorker"/> backed by the official <c>Google.GenAI</c> SDK.
/// Credentials are read from environment variables at runtime and never stored in config files.
/// </summary>
public sealed record GeminiSttOptions(
    string ModelId = "gemini-2.5-flash",
    string ApiKeyEnvVar = "GEMINI_API_KEY",
    string SecondaryApiKeyEnvVar = "GOOGLE_API_KEY",
    string BaseUrlEnvVar = "GEMINI_BASE_URL",
    string? ApiKey = null,
    string? BaseUrl = null,
    string? ApiVersion = null,
    string? Prompt = null,
    double Temperature = 0.0,
    int TimeoutSeconds = 60,
    int SampleRate = 16000,
    Func<HttpClient>? HttpClientFactory = null);
