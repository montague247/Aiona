using System.Text;
using System.Text.Json;

namespace Aiona.Tools.Builtins;

/// <summary>Shared reader and ID/JSON utilities for <c>models/speaker/profiles.json</c>.</summary>
internal static class SpeakerProfileCatalog
{
    public static IReadOnlyList<RegisteredSpeakerProfileInfo> LoadProfiles(string? profilesPath)
    {
        var result = new List<RegisteredSpeakerProfileInfo>();
        if (string.IsNullOrWhiteSpace(profilesPath) || !File.Exists(profilesPath))
        {
            return result;
        }

        try
        {
            using var stream = File.OpenRead(profilesPath);
            using var doc = JsonDocument.Parse(stream);
            if (!doc.RootElement.TryGetProperty("speakers", out var speakersEl)
                || speakersEl.ValueKind != JsonValueKind.Object)
            {
                return result;
            }

            foreach (var prop in speakersEl.EnumerateObject())
            {
                var displayName = prop.Name.Trim();
                var speakerId = SlugifyId(displayName);
                var language = "unknown";
                var sampleCount = 0;
                string? updatedAt = null;

                if (prop.Value.ValueKind == JsonValueKind.Object)
                {
                    var obj = prop.Value;
                    var storedId = ReadOptionalString(obj, "speaker_id");
                    if (!string.IsNullOrWhiteSpace(storedId))
                    {
                        speakerId = storedId.Trim();
                    }

                    var storedLang = ReadOptionalString(obj, "language");
                    if (!string.IsNullOrWhiteSpace(storedLang))
                    {
                        language = SpeakerRegistrationLocalization.NormalizeLanguage(storedLang, storedLang);
                    }

                    updatedAt = ReadOptionalString(obj, "updated_at") ?? ReadOptionalString(obj, "created_at");

                    if (obj.TryGetProperty("samples", out var samplesEl) && samplesEl.ValueKind == JsonValueKind.Array)
                    {
                        sampleCount = samplesEl.GetArrayLength();
                    }
                }

                result.Add(new RegisteredSpeakerProfileInfo(
                    SpeakerId: speakerId,
                    Name: displayName,
                    Language: language,
                    SampleCount: sampleCount,
                    UpdatedAt: updatedAt));
            }
        }
        catch (Exception ex) when (ex is IOException or JsonException)
        {
        }

        return result
            .OrderBy(static s => s.Name, StringComparer.OrdinalIgnoreCase)
            .ToList();
    }

    public static HashSet<string> LoadSpeakerIds(string? profilesPath)
    {
        var ids = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var profile in LoadProfiles(profilesPath))
        {
            ids.Add(SlugifyId(profile.Name));
            if (!string.IsNullOrWhiteSpace(profile.SpeakerId))
            {
                ids.Add(profile.SpeakerId.Trim());
            }
        }

        return ids;
    }

    public static string SlugifyId(string raw)
    {
        var sb = new StringBuilder(raw.Length);
        var prevUnderscore = false;
        foreach (var ch in raw.Trim().ToLowerInvariant())
        {
            if (char.IsAsciiLetterOrDigit(ch) || ch is '-' or '_')
            {
                sb.Append(ch);
                prevUnderscore = ch == '_';
            }
            else if (!prevUnderscore && sb.Length > 0)
            {
                sb.Append('_');
                prevUnderscore = true;
            }
        }

        var trimmed = sb.ToString().Trim('_');
        return string.IsNullOrWhiteSpace(trimmed) ? "speaker" : trimmed;
    }

    public static string? ReadOptionalString(JsonElement root, string name) =>
        TryGetPropertyIgnoreCase(root, name, out var el) && el.ValueKind == JsonValueKind.String
            ? el.GetString()
            : null;

    public static bool TryGetPropertyIgnoreCase(JsonElement root, string name, out JsonElement value)
    {
        if (root.ValueKind == JsonValueKind.Object)
        {
            if (root.TryGetProperty(name, out value))
            {
                return true;
            }

            foreach (var prop in root.EnumerateObject())
            {
                if (prop.Name.Equals(name, StringComparison.OrdinalIgnoreCase))
                {
                    value = prop.Value;
                    return true;
                }
            }
        }

        value = default;
        return false;
    }
}
