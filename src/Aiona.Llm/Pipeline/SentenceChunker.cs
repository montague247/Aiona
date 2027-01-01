using System.Runtime.CompilerServices;
using System.Text;

namespace Aiona.Llm.Pipeline;

/// <summary>Splits streamed LLM token deltas into complete sentences for low-latency TTS synthesis.</summary>
public static class SentenceChunker
{
    public static async IAsyncEnumerable<string> ChunkToSentencesAsync(
        IAsyncEnumerable<string> tokenDeltas,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        var buffer = new StringBuilder();
        await foreach (var delta in tokenDeltas.WithCancellation(cancellationToken))
        {
            if (string.IsNullOrEmpty(delta)) continue;
            buffer.Append(delta);

            while (TryExtractSentence(buffer, out var sentence))
            {
                if (!string.IsNullOrWhiteSpace(sentence))
                {
                    yield return sentence;
                }
            }
        }

        var tail = buffer.ToString().Trim();
        if (!string.IsNullOrWhiteSpace(tail))
        {
            yield return tail;
        }
    }

    private static bool TryExtractSentence(StringBuilder buffer, out string sentence)
    {
        for (var i = 0; i < buffer.Length; i++)
        {
            var ch = buffer[i];
            if (ch is '.' or '!' or '?' or '\n')
            {
                var atEnd = i == buffer.Length - 1;
                var nextIsSpace = !atEnd && char.IsWhiteSpace(buffer[i + 1]);
                if (ch == '\n' || nextIsSpace || (atEnd && buffer.Length >= 24))
                {
                    sentence = buffer.ToString(0, i + 1).Trim();
                    buffer.Remove(0, i + 1);
                    return sentence.Length > 0;
                }
            }
        }

        sentence = string.Empty;
        return false;
    }
}
