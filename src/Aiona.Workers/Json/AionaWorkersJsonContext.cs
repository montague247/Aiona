using System.Text.Json.Serialization;
using Aiona.Workers.Contracts;

namespace Aiona.Workers.Json;

/// <summary>AOT source-generated JSON serialization context for worker IPC and archive contracts.</summary>
[JsonSourceGenerationOptions(
    PropertyNameCaseInsensitive = true,
    WriteIndented = true,
    DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull)]
[JsonSerializable(typeof(WakewordWorkerWireMessage))]
[JsonSerializable(typeof(WakewordWorkerCommand))]
[JsonSerializable(typeof(AudioArchiveRecord))]
[JsonSerializable(typeof(AudioArchiveStatus))]
[JsonSerializable(typeof(PythonSpeakerRegistrationJsonResult))]
public sealed partial class AionaWorkersJsonContext : JsonSerializerContext;
