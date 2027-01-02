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
        var payload = new OllamaChatRequestPayload(
            request.ModelId,
            msgs,
            Stream: true,
            new OllamaOptionsPayload(request.Temperature));

        using var httpReq = new HttpRequestMessage(HttpMethod.Post, $"{_baseUrl}/api/chat")
        {
            Content = JsonContent.Create(payload, OllamaJsonContext.Default.OllamaChatRequestPayload)
        };

        using var resp = await _http.SendAsync(httpReq, HttpCompletionOption.ResponseHeadersRead, cancellationToken);
        resp.EnsureSuccessStatusCode();

        await using var stream = await resp.Content.ReadAsStreamAsync(cancellationToken);
        using var reader = new StreamReader(stream, Encoding.UTF8);

        var sb = new StringBuilder();
        long? firstTokenMs = null;
        while (await reader.ReadLineAsync(cancellationToken) is { } line)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (string.IsNullOrWhiteSpace(line)) continue;

            var parsed = JsonSerializer.Deserialize(line, OllamaJsonContext.Default.OllamaChatStreamLine);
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

            if (parsed?.Done == true)
            {
                break;
            }
        }

        sw.Stop();
        var full = sb.ToString().Trim();
        var (speakable, thinking) = SplitThinking(full, request.StripThinking);
        var final = new LlmCompletionResponse(request.ModelId, full, speakable, thinking, [], sw.ElapsedMilliseconds);
        _log.Information(
            "[Ollama] Completed {Model} in {ElapsedMs}ms (firstTokenMs={FirstTokenMs}, speakableChars={SpeakableChars}, thinkingChars={ThinkingChars})",
            request.ModelId,
            sw.ElapsedMilliseconds,
            firstTokenMs ?? sw.ElapsedMilliseconds,
            speakable.Length,
            thinking.Length);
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
            list.Add(new OllamaChatMessagePayload(msg.Role, msg.Content));
        }

        return list;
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
