namespace Aiona.Workers.Runtime;

/// <summary>
/// Configuration for <see cref="OpenAiSttWorker"/>.
/// Credentials are read from environment variables at runtime rather than stored in config files.
/// </summary>
public sealed record OpenAiSttOptions(
    string ModelId = "gpt-transcribe",
    string ApiKeyEnvVar = "OPENAI_API_KEY",
    string BaseUrlEnvVar = "OPENAI_BASE_URL",
    string DefaultBaseUrl = "https://api.openai.com/v1",
    string? ApiKey = null,
    string? BaseUrl = null,
    string? Prompt = null,
    double Temperature = 0.0,
    int TimeoutSeconds = 60,
    int SampleRate = 16000);
