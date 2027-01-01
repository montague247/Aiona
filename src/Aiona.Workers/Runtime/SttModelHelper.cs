namespace Aiona.Workers.Runtime;

/// <summary>
/// Shared model-identifier and language-hint normalization helpers for STT workers.
/// </summary>
public static class SttModelHelper
{
    /// <summary>
    /// Strips matching provider prefixes such as <c>openai:</c> or <c>google/</c>.
    /// </summary>
    public static string StripProviderPrefix(
        string? modelId,
        string defaultModelId,
        params ReadOnlySpan<string> prefixes)
    {
        if (string.IsNullOrWhiteSpace(modelId))
        {
            return defaultModelId;
        }

        var trimmed = modelId.Trim();
        foreach (var prefix in prefixes)
        {
            if (trimmed.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
            {
                trimmed = trimmed[prefix.Length..].Trim();
                break;
            }
        }

        return string.IsNullOrWhiteSpace(trimmed) ? defaultModelId : trimmed;
    }

    /// <summary>
    /// Normalizes a BCP-47 language hint (for example <c>de-DE</c> -> <c>de</c>).
    /// </summary>
    public static string? NormalizeLanguageHint(string? languageHint)
    {
        if (string.IsNullOrWhiteSpace(languageHint))
        {
            return null;
        }

        var normalized = languageHint.Trim().Replace('_', '-').ToLowerInvariant();
        var dashIdx = normalized.IndexOf('-');
        return dashIdx > 0 ? normalized[..dashIdx] : normalized;
    }

    /// <summary>
    /// Returns true if <paramref name="modelId"/> targets any external cloud STT provider.
    /// </summary>
    public static bool IsCloudSttModel(string? modelId) =>
        OpenAiSttWorker.IsOpenAiSttModel(modelId)
        || GeminiSttWorker.IsGeminiSttModel(modelId);
}
