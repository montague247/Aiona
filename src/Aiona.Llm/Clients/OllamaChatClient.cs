using System.Diagnostics;
using System.Net.Http.Json;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using Aiona.Llm.Abstractions;
using Serilog;

namespace Aiona.Llm.Clients;

/// <summary>NativeAOT-compatible Ollama REST + streaming NDJSON chat &amp; embedding client.</summary>
public sealed partial class OllamaChatClient : IAionaChatClient, IAionaEmbeddingClient
{
    private readonly HttpClient _http;
    private readonly string _baseUrl;
    private readonly ILogger _log = Log.ForContext<OllamaChatClient>();

    public OllamaChatClient(HttpClient httpClient, string baseUrl = "http://127.0.0.1:11434")
    {
        _http = httpClient;
        _baseUrl = baseUrl.TrimEnd('/');
    }

    public async Task<bool> IsReachableAsync(CancellationToken cancellationToken = default)
    {
        var models = await ListAvailableModelsAsync(cancellationToken).ConfigureAwait(false);
        return models.Count > 0 || await ProbeTagsEndpointAsync(cancellationToken).ConfigureAwait(false);
    }

    public async Task<IReadOnlyList<string>> ListAvailableModelsAsync(CancellationToken cancellationToken = default)
    {
        try
        {
            using var resp = await _http.GetAsync($"{_baseUrl}/api/tags", cancellationToken).ConfigureAwait(false);
            if (!resp.IsSuccessStatusCode)
            {
                return [];
            }

            await using var stream = await resp.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
            var payload = await JsonSerializer.DeserializeAsync(
                stream,
                OllamaJsonContext.Default.OllamaTagsResponsePayload,
                cancellationToken).ConfigureAwait(false);
            if (payload?.Models is null || payload.Models.Count == 0)
            {
                return [];
            }

            return payload.Models
                .Select(static m => m.Name?.Trim())
                .Where(static n => !string.IsNullOrWhiteSpace(n))
                .Cast<string>()
                .Distinct(StringComparer.OrdinalIgnoreCase)
                .ToList();
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            _log.Debug(ex, "Unable to list installed Ollama models from {BaseUrl}", _baseUrl);
            return [];
        }
    }

    private async Task<bool> ProbeTagsEndpointAsync(CancellationToken cancellationToken)
    {
        try
        {
            using var resp = await _http.GetAsync($"{_baseUrl}/api/tags", cancellationToken).ConfigureAwait(false);
            return resp.IsSuccessStatusCode;
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            return false;
        }
    }

    public async Task<LlmCompletionResponse> CompleteAsync(LlmCompletionRequest request, CancellationToken cancellationToken = default)
    {
        LlmCompletionResponse? final = null;
        await foreach (var chunk in StreamAsync(request, cancellationToken))
        {
            if (chunk.IsCompleted && chunk.FinalResponse is not null)
            {
                final = chunk.FinalResponse;
            }
        }

        return final ?? new LlmCompletionResponse(request.ModelId, string.Empty, string.Empty, string.Empty, [], 0);
    }

    public async IAsyncEnumerable<LlmStreamChunk> StreamAsync(
        LlmCompletionRequest request,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        var sw = Stopwatch.StartNew();
        var msgs = BuildMessages(request);
        var tools = BuildTools(request.Tools);
        var payload = new OllamaChatRequestPayload(
            request.ModelId,
            msgs,
            Stream: true,
            new OllamaOptionsPayload(request.Temperature),
            Tools: tools);

        using var httpReq = new HttpRequestMessage(HttpMethod.Post, $"{_baseUrl}/api/chat")
        {
            Content = JsonContent.Create(payload, OllamaJsonContext.Default.OllamaChatRequestPayload)
        };

        using var resp = await _http.SendAsync(httpReq, HttpCompletionOption.ResponseHeadersRead, cancellationToken);
        resp.EnsureSuccessStatusCode();

        await using var stream = await resp.Content.ReadAsStreamAsync(cancellationToken);
        using var reader = new StreamReader(stream, Encoding.UTF8);

        var sb = new StringBuilder();
        var thinkingSb = new StringBuilder();
        var toolCalls = new List<ChatToolCall>();
        long? firstTokenMs = null;
        while (await reader.ReadLineAsync(cancellationToken) is { } line)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (string.IsNullOrWhiteSpace(line)) continue;

            var parsed = JsonSerializer.Deserialize(line, OllamaJsonContext.Default.OllamaChatStreamLine);
            if (parsed?.Message?.Thinking is { Length: > 0 } thinkingDelta)
            {
                firstTokenMs ??= sw.ElapsedMilliseconds;
                thinkingSb.Append(thinkingDelta);
            }

            if (parsed?.Message?.Content is { Length: > 0 } delta)
            {
                if (firstTokenMs is null)
                {
                    firstTokenMs = sw.ElapsedMilliseconds;
                    _log.Information(
                        "[Ollama] Streaming started for {Model} (firstTokenMs={FirstTokenMs})",
                        request.ModelId,
                        firstTokenMs.Value);
                }

                sb.Append(delta);
                yield return new LlmStreamChunk(delta, IsCompleted: false);
            }

            if (parsed?.Message?.ToolCalls is { Count: > 0 } chunkCalls)
            {
                firstTokenMs ??= sw.ElapsedMilliseconds;
                foreach (var call in chunkCalls)
                {
                    var name = call.Function?.Name?.Trim();
                    if (string.IsNullOrWhiteSpace(name))
                    {
                        continue;
                    }

                    var callId = string.IsNullOrWhiteSpace(call.Id)
                        ? $"call_{toolCalls.Count}"
                        : call.Id.Trim();
                    var argsJson = SerializeArgumentsElement(call.Function?.Arguments ?? default);
                    toolCalls.Add(new ChatToolCall(callId, name, argsJson));
                }
            }

            if (parsed?.Done == true)
            {
                break;
            }
        }

        sw.Stop();
        var full = sb.ToString().Trim();
        var (speakable, tagThinking) = SplitThinking(full, request.StripThinking);
        var nativeThinking = thinkingSb.ToString().Trim();
        var combinedThinking = MergeThinking(nativeThinking, tagThinking);
        var final = new LlmCompletionResponse(request.ModelId, full, speakable, combinedThinking, toolCalls, sw.ElapsedMilliseconds);
        _log.Information(
            "[Ollama] Completed {Model} in {ElapsedMs}ms (firstTokenMs={FirstTokenMs}, speakableChars={SpeakableChars}, thinkingChars={ThinkingChars}, toolCalls={ToolCallCount})",
            request.ModelId,
            sw.ElapsedMilliseconds,
            firstTokenMs ?? sw.ElapsedMilliseconds,
            speakable.Length,
            combinedThinking.Length,
            toolCalls.Count);
        yield return new LlmStreamChunk(string.Empty, IsCompleted: true, final);
    }

    public async Task<float[]> EmbedAsync(string modelId, string text, CancellationToken cancellationToken = default)
    {
        var payload = new OllamaEmbedRequestPayload(modelId, text);
        using var content = JsonContent.Create(payload, OllamaJsonContext.Default.OllamaEmbedRequestPayload);
        using var resp = await _http.PostAsync($"{_baseUrl}/api/embed", content, cancellationToken);
        resp.EnsureSuccessStatusCode();

        await using var stream = await resp.Content.ReadAsStreamAsync(cancellationToken);
        var result = await JsonSerializer.DeserializeAsync(stream, OllamaJsonContext.Default.OllamaEmbedResponsePayload, cancellationToken);
        return result?.Embeddings is { Length: > 0 } embs ? embs[0] : [];
    }

    private static List<OllamaChatMessagePayload> BuildMessages(LlmCompletionRequest req)
    {
        var list = new List<OllamaChatMessagePayload>();
        if (!string.IsNullOrWhiteSpace(req.SystemPrompt))
        {
            list.Add(new OllamaChatMessagePayload("system", req.SystemPrompt));
        }

        foreach (var msg in req.Messages)
        {
            List<OllamaToolCallPayload>? toolCalls = null;
            if (msg.ToolCalls is { Count: > 0 })
            {
                toolCalls = new List<OllamaToolCallPayload>(msg.ToolCalls.Count);
                for (var i = 0; i < msg.ToolCalls.Count; i++)
                {
                    var call = msg.ToolCalls[i];
                    var argsElem = ParseJsonElementOrEmptyObject(call.ArgumentsJson);
                    toolCalls.Add(new OllamaToolCallPayload(
                        Id: call.CallId,
                        Function: new OllamaToolCallFunctionPayload(Index: i, Name: call.ToolName, Arguments: argsElem)));
                }
            }

            list.Add(new OllamaChatMessagePayload(
                Role: msg.Role,
                Content: msg.Content,
                ToolCalls: toolCalls,
                ToolName: msg.ToolName,
                ToolCallId: msg.ToolCallId));
        }

        return list;
    }

    private static List<OllamaToolDefinitionPayload>? BuildTools(IReadOnlyList<LlmToolDefinition>? tools)
    {
        if (tools is null || tools.Count == 0)
        {
            return null;
        }

        var list = new List<OllamaToolDefinitionPayload>(tools.Count);
        foreach (var tool in tools)
        {
            list.Add(new OllamaToolDefinitionPayload(
                Type: "function",
                Function: new OllamaToolFunctionPayload(
                    Name: tool.Name,
                    Description: tool.Description,
                    Parameters: ParseJsonElementOrEmptyObject(tool.ParametersSchemaJson))));
        }

        return list;
    }

    private static JsonElement ParseJsonElementOrEmptyObject(string? json)
    {
        if (!string.IsNullOrWhiteSpace(json))
        {
            try
            {
                using var doc = JsonDocument.Parse(json);
                return doc.RootElement.Clone();
            }
            catch (JsonException)
            {
            }
        }

        using var fallback = JsonDocument.Parse("{}");
        return fallback.RootElement.Clone();
    }

    private static string SerializeArgumentsElement(JsonElement element) =>
        element.ValueKind switch
        {
            JsonValueKind.Object => element.GetRawText(),
            JsonValueKind.String => string.IsNullOrWhiteSpace(element.GetString()) ? "{}" : element.GetString()!,
            _ => "{}",
        };

    private static string MergeThinking(string nativeThinking, string tagThinking)
    {
        if (string.IsNullOrWhiteSpace(nativeThinking)) return tagThinking;
        if (string.IsNullOrWhiteSpace(tagThinking)) return nativeThinking;
        return $"{nativeThinking}\n{tagThinking}";
    }

    public static (string Speakable, string Thinking) SplitThinking(string raw, bool stripThinking)
    {
        if (string.IsNullOrWhiteSpace(raw)) return (string.Empty, string.Empty);

        var matches = ThinkRegex().Matches(raw);
        var thinking = string.Join("\n", matches.Select(m => m.Groups[1].Value.Trim())).Trim();
        var speakable = stripThinking ? ThinkRegex().Replace(raw, " ") : raw;
        speakable = MarkdownNoiseRegex().Replace(speakable, " ");
        speakable = MultiSpaceRegex().Replace(speakable, " ").Trim();
        return (speakable, thinking);
    }

    [GeneratedRegex(@"<think>(.*?)</think>", RegexOptions.IgnoreCase | RegexOptions.Singleline)]
    private static partial Regex ThinkRegex();

    [GeneratedRegex(@"[`*_#]+")]
    private static partial Regex MarkdownNoiseRegex();

    [GeneratedRegex(@"\s+")]
    private static partial Regex MultiSpaceRegex();
}
