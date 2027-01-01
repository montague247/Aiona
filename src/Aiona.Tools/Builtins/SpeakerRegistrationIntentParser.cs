using System.Text.RegularExpressions;

namespace Aiona.Tools.Builtins;

/// <summary>Simple deterministic EN/DE intent and name matcher simulating LLM tool dispatch for speaker registration.</summary>
public static partial class SpeakerRegistrationIntentParser
{
    private static readonly string[] GermanTriggers =
    [
        "sprecher registrieren",
        "spreche registrieren",
        "stimmprofil registrieren",
        "stimme registrieren",
        "neuen sprecher registrieren",
        "registriere sprecher",
        "registriere einen sprecher",
        "registriere meine stimme",
        "registriere mich",
        "sprechererkennung registrieren",
        "sprecher anlegen",
        "stimme einlernen"
    ];

    private static readonly string[] EnglishTriggers =
    [
        "register speaker",
        "register a speaker",
        "register new speaker",
        "register my voice",
        "register voice",
        "enroll speaker",
        "enroll my voice",
        "enroll voice",
        "speaker registration",
        "voice registration"
    ];

    private static readonly HashSet<string> CancelPhrases = new(StringComparer.OrdinalIgnoreCase)
    {
        "cancel",
        "abort",
        "stop",
        "nevermind",
        "never mind",
        "abbrechen",
        "stopp",
        "vergiss es"
    };

    [GeneratedRegex(@"^(?:(?:hey|hi|hallo|hello|ok|okay)[\s,.:!?-]+)*(?:my name is|i am|i'm|call me|it's|this is|mein name ist|ich heiße|ich heisse|ich bin|nenn mich|man nennt mich|hier ist)\s+", RegexOptions.IgnoreCase)]
    private static partial Regex NamePrefixRegex();

    [GeneratedRegex(@"(?:\b(?:with the name|with name|named|called|as|for|mit dem namen|mit namen|namens|als|für)\s+)([A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ0-9 _-]{0,40})", RegexOptions.IgnoreCase)]
    private static partial Regex InlineNameConnectorRegex();

    public static SpeakerRegistrationIntent? TryMatchStartIntent(string? transcriptText, string? detectedLanguage = null)
    {
        if (string.IsNullOrWhiteSpace(transcriptText))
        {
            return null;
        }

        var normalized = transcriptText.Trim();
        var lower = normalized.ToLowerInvariant();

        string? matchedTrigger = null;
        var matchedGerman = false;

        foreach (var phrase in GermanTriggers)
        {
            if (lower.Contains(phrase, StringComparison.Ordinal))
            {
                matchedTrigger = phrase;
                matchedGerman = true;
                break;
            }
        }

        if (matchedTrigger is null)
        {
            foreach (var phrase in EnglishTriggers)
            {
                if (lower.Contains(phrase, StringComparison.Ordinal))
                {
                    matchedTrigger = phrase;
                    break;
                }
            }
        }

        if (matchedTrigger is null)
        {
            return null;
        }

        var language = matchedGerman
            ? "de"
            : SpeakerRegistrationLocalization.NormalizeLanguage(detectedLanguage, "en");

        var speakerName = ExtractInlineName(normalized, matchedTrigger);
        return new SpeakerRegistrationIntent(speakerName, language);
    }

    public static bool TryExtractFollowUpName(string? transcriptText, out string? name, out bool isCancel)
    {
        name = null;
        isCancel = false;
        if (string.IsNullOrWhiteSpace(transcriptText))
        {
            return false;
        }

        var cleaned = transcriptText.Trim().Trim('.', '!', '?', ',', ';', ':', '"', '\'');
        if (CancelPhrases.Contains(cleaned))
        {
            isCancel = true;
            return true;
        }

        var stripped = NamePrefixRegex().Replace(cleaned, string.Empty).Trim();
        stripped = stripped.Trim('.', '!', '?', ',', ';', ':', '"', '\'');
        if (stripped.Length < 2)
        {
            return false;
        }

        var wordCount = stripped.Split(' ', StringSplitOptions.RemoveEmptyEntries).Length;
        if (wordCount is < 1 or > 4)
        {
            return false;
        }

        name = stripped;
        return true;
    }

    private static string? ExtractInlineName(string originalText, string matchedTrigger)
    {
        var connectorMatch = InlineNameConnectorRegex().Match(originalText);
        if (connectorMatch.Success)
        {
            var candidate = connectorMatch.Groups[1].Value.Trim().Trim('.', '!', '?', ',');
            if (candidate.Length >= 2)
            {
                return candidate;
            }
        }

        var idx = originalText.IndexOf(matchedTrigger, StringComparison.OrdinalIgnoreCase);
        if (idx < 0)
        {
            return null;
        }

        var trailing = originalText[(idx + matchedTrigger.Length)..].Trim();
        trailing = trailing.Trim('.', '!', '?', ',', ':', ';');
        if (string.IsNullOrWhiteSpace(trailing))
        {
            return null;
        }

        var words = trailing.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        if (words.Length is >= 1 and <= 2)
        {
            return trailing;
        }

        return null;
    }
}
