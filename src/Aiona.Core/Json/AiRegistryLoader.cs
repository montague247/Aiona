using System.Text.Json;
using Aiona.Core.Config;

namespace Aiona.Core.Json;

/// <summary>AOT-safe loader for config/ai_registry.json and BrainOptions.</summary>
public static class AiRegistryLoader
{
    public static AiRegistryDocument LoadFromFile(string path)
    {
        if (!File.Exists(path))
        {
            throw new FileNotFoundException($"AI registry file not found: {path}", path);
        }

        using var stream = File.OpenRead(path);
        var doc = JsonSerializer.Deserialize(stream, AionaCoreJsonContext.Default.AiRegistryDocument);
        return doc ?? throw new InvalidDataException($"Failed to parse AI registry JSON: {path}");
    }

    public static BrainOptions LoadBrainOptionsOrDefault(string? path)
    {
        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
        {
            return new BrainOptions();
        }

        using var stream = File.OpenRead(path);
        return JsonSerializer.Deserialize(stream, AionaCoreJsonContext.Default.BrainOptions) ?? new BrainOptions();
    }
}
