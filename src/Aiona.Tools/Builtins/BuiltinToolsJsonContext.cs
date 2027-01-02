using System.Text.Json.Serialization;
using Aiona.Core.Platform;

namespace Aiona.Tools.Builtins;

[JsonSerializable(typeof(MemoryForgotSummary))]
[JsonSerializable(typeof(ReminderCreatedSummary))]
[JsonSerializable(typeof(RegisterSpeakerSummary))]
[JsonSerializable(typeof(RegisteredSpeakerProfileInfo))]
[JsonSerializable(typeof(ListSpeakersSummary))]
[JsonSerializable(typeof(IReadOnlyList<string>))]
[JsonSerializable(typeof(PlatformEnvironmentInfo))]
internal sealed partial class BuiltinToolsJsonContext : JsonSerializerContext;
