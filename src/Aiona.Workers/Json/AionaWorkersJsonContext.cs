using System.Text.Json.Serialization;
using Aiona.Workers.Contracts;

namespace Aiona.Workers.Json;

[JsonSourceGenerationOptions(
    PropertyNameCaseInsensitive = true,
    WriteIndented = true,
    DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull)]
[JsonSerializable(typeof(WakewordWorkerWireMessage))]
[JsonSerializable(typeof(WakewordWorkerCommand))]
[JsonSerializable(typeof(TtsWorkerWireMessage))]
[JsonSerializable(typeof(TtsWorkerCommand))]
[JsonSerializable(typeof(AudioArchiveRecord))]
[JsonSerializable(typeof(AudioArchiveStatus))]
[JsonSerializable(typeof(AiArchiveMessageRecord))]
[JsonSerializable(typeof(AiArchiveRecord))]
[JsonSerializable(typeof(IReadOnlyList<AiArchiveRecord>))]
[JsonSerializable(typeof(AiArchiveStatus))]
[JsonSerializable(typeof(PythonSpeakerRegistrationJsonResult))]
[JsonSerializable(typeof(OpenAiTranscriptionResponse))]
[JsonSerializable(typeof(GeminiSttTranscriptPayload))]
[JsonSerializable(typeof(SttTranscriptResult))]
public sealed partial class AionaWorkersJsonContext : JsonSerializerContext;
