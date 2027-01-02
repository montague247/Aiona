namespace Aiona.Tools.Builtins;

/// <summary>Localized prompts and calibration sentences for multi-language speaker enrollment and listing.</summary>
public static class SpeakerRegistrationLocalization
{
    private static readonly Dictionary<string, SpeakerRegistrationStrings> StringsByLang = new(StringComparer.OrdinalIgnoreCase)
    {
        ["en"] = new SpeakerRegistrationStrings(
            AskNameFormat: "I would like to register your voice for speaker identification (Speaker ID: {0}). What is your name?",
            CalibrationIntroFormat: "Thank you, {0}! Your unique speaker ID is {1}. To calibrate your voice profile, please read these phrases aloud:",
            RegisteredFormat: "Speaker profile registered for {0} with ID {1} ({2} voice sample(s) saved).",
            DuplicateIdFormat: "Speaker ID '{0}' is already registered. Please choose another ID or omit speaker_id to generate a unique one.",
            NoSpeakersRegistered: "There are currently no registered speakers.",
            ListSpeakersSingleFormat: "There is 1 registered speaker: {0}.",
            ListSpeakersMultipleFormat: "There are {0} registered speakers: {1}.",
            SampleSingular: "sample",
            SamplePlural: "samples",
            CalibrationPhrases:
            [
                "Hello Aiona, today I am calibrating my voice profile for reliable speaker recognition.",
                "The quick brown fox jumps over the lazy dog near the quiet riverbank.",
                "Please set a reminder for tomorrow morning at nine o'clock and check today's weather.",
                "Numbers zero one two three four five six seven eight nine help capture crisp pronunciation."
            ]),
        ["de"] = new SpeakerRegistrationStrings(
            AskNameFormat: "Ich möchte deine Stimme gerne für die Sprechererkennung registrieren (Sprecher-ID: {0}). Wie heißt du?",
            CalibrationIntroFormat: "Danke, {0}! Deine eindeutige Sprecher-ID lautet {1}. Um dein Stimmprofil zu kalibrieren, lies bitte diese Sätze laut vor:",
            RegisteredFormat: "Stimmprofil für {0} mit der eindeutigen ID {1} wurde registriert ({2} Sprachprobe(n) gespeichert).",
            DuplicateIdFormat: "Die Sprecher-ID '{0}' ist bereits vergeben. Bitte wähle eine andere ID oder lass speaker_id leer.",
            NoSpeakersRegistered: "Es sind aktuell keine Sprecher registriert.",
            ListSpeakersSingleFormat: "Es ist 1 Sprecher registriert: {0}.",
            ListSpeakersMultipleFormat: "Es sind {0} Sprecher registriert: {1}.",
            SampleSingular: "Sprachprobe",
            SamplePlural: "Sprachproben",
            CalibrationPhrases:
            [
                "Hallo Aiona, heute kalibriere ich mein Stimmprofil für eine sichere Sprechererkennung.",
                "Bitte stell einen Timer auf zehn Minuten und sag mir, wie das Wetter morgen wird.",
                "Zwölf große Boxkämpfer jagen Viktor quer über den großen Sylter Deich.",
                "Die Zahlen null eins zwei drei vier fünf sechs sieben acht neun klingen klar und deutlich."
            ]),
        ["fr"] = new SpeakerRegistrationStrings(
            AskNameFormat: "Je souhaite enregistrer votre voix pour l'identification du locuteur (ID : {0}). Quel est votre nom ?",
            CalibrationIntroFormat: "Merci, {0} ! Votre identifiant unique est {1}. Pour calibrer votre profil vocal, veuillez lire ces phrases à voix haute :",
            RegisteredFormat: "Profil vocal enregistré pour {0} avec l'identifiant {1} ({2} échantillon(s) vocal(aux)).",
            DuplicateIdFormat: "L'identifiant '{0}' est déjà utilisé. Veuillez en choisir un autre.",
            NoSpeakersRegistered: "Aucun locuteur n'est actuellement enregistré.",
            ListSpeakersSingleFormat: "1 locuteur est enregistré : {0}.",
            ListSpeakersMultipleFormat: "{0} locuteurs sont enregistrés : {1}.",
            SampleSingular: "échantillon",
            SamplePlural: "échantillons",
            CalibrationPhrases:
            [
                "Bonjour Aiona, je calibre aujourd'hui mon profil vocal pour une reconnaissance fiable.",
                "Règle un minuteur pour demain matin à neuf heures et vérifie la météo du jour."
            ]),
        ["es"] = new SpeakerRegistrationStrings(
            AskNameFormat: "Quiero registrar tu voz para la identificación de hablante (ID: {0}). ¿Cómo te llamas?",
            CalibrationIntroFormat: "Gracias, {0}. Tu identificador único es {1}. Para calibrar tu perfil de voz, lee estas frases en voz alta:",
            RegisteredFormat: "Perfil de voz registrado para {0} con ID {1} ({2} muestra(s) guardada(s)).",
            DuplicateIdFormat: "El ID de hablante '{0}' ya está en uso. Elige otro o déjalo vacío.",
            NoSpeakersRegistered: "Actualmente no hay hablantes registrados.",
            ListSpeakersSingleFormat: "Hay 1 hablante registrado: {0}.",
            ListSpeakersMultipleFormat: "Hay {0} hablantes registrados: {1}.",
            SampleSingular: "muestra",
            SamplePlural: "muestras",
            CalibrationPhrases:
            [
                "Hola Aiona, hoy estoy calibrando mi perfil de voz para una identificación precisa.",
                "Por favor pon una alarma para mañana a las nueve y revisa el clima de hoy."
            ])
    };

    public static string NormalizeLanguage(string? rawLanguage, string fallback = "en")
    {
        var candidate = string.IsNullOrWhiteSpace(rawLanguage) ? fallback : rawLanguage.Trim();
        var lower = candidate.ToLowerInvariant();
        if (lower.StartsWith("de", StringComparison.Ordinal) || lower is "german" or "deutsch")
        {
            return "de";
        }

        if (lower.StartsWith("en", StringComparison.Ordinal) || lower is "english" or "englisch")
        {
            return "en";
        }

        if (lower.StartsWith("fr", StringComparison.Ordinal) || lower is "french" or "französisch")
        {
            return "fr";
        }

        if (lower.StartsWith("es", StringComparison.Ordinal) || lower is "spanish" or "spanisch")
        {
            return "es";
        }

        return StringsByLang.ContainsKey(lower) ? lower : "en";
    }

    internal static SpeakerRegistrationStrings GetStrings(string language) =>
        StringsByLang.TryGetValue(language, out var s) ? s : StringsByLang["en"];

    public static IReadOnlyList<string> SelectCalibrationPhrases(string language, int count)
    {
        var pool = GetStrings(language).CalibrationPhrases;
        var safeCount = Math.Clamp(count, 1, 8);
        var result = new List<string>(safeCount);
        for (var i = 0; i < safeCount; i++)
        {
            result.Add(pool[i % pool.Count]);
        }

        return result;
    }

    public static string FormatSpeakerList(string language, IReadOnlyList<RegisteredSpeakerProfileInfo> speakers)
    {
        var strings = GetStrings(language);
        if (speakers.Count == 0)
        {
            return strings.NoSpeakersRegistered;
        }

        var entries = speakers.Select(s =>
        {
            var unit = s.SampleCount == 1 ? strings.SampleSingular : strings.SamplePlural;
            return $"{s.Name} ({s.SpeakerId}, {s.SampleCount} {unit})";
        });
        var joined = string.Join(", ", entries);
        return speakers.Count == 1
            ? string.Format(strings.ListSpeakersSingleFormat, joined)
            : string.Format(strings.ListSpeakersMultipleFormat, speakers.Count, joined);
    }
}
