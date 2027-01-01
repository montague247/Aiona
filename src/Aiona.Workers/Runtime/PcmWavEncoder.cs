using System.Buffers.Binary;
using System.Text;

namespace Aiona.Workers.Runtime;

/// <summary>
/// Encodes and decodes mono PCM16 RIFF/WAVE payloads for archiving and STT workers.
/// </summary>
public static class PcmWavEncoder
{
    public const int HeaderSizeBytes = 44;

    /// <summary>
    /// Writes a canonical 44-byte PCM RIFF/WAVE header into <paramref name="header"/>.
    /// </summary>
    public static void WriteWavHeader(
        Span<byte> header,
        int dataSizeBytes,
        int sampleRate = 16000,
        short channels = 1,
        short bitsPerSample = 16)
    {
        if (header.Length < HeaderSizeBytes)
        {
            throw new ArgumentException($"Header buffer must be at least {HeaderSizeBytes} bytes.", nameof(header));
        }

        if (sampleRate <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(sampleRate), "Sample rate must be positive.");
        }

        var blockAlign = (short)(channels * (bitsPerSample / 8));
        var byteRate = sampleRate * blockAlign;

        Encoding.ASCII.GetBytes("RIFF", header[..4]);
        BinaryPrimitives.WriteInt32LittleEndian(header[4..8], 36 + dataSizeBytes);
        Encoding.ASCII.GetBytes("WAVE", header[8..12]);
        Encoding.ASCII.GetBytes("fmt ", header[12..16]);
        BinaryPrimitives.WriteInt32LittleEndian(header[16..20], 16);
        BinaryPrimitives.WriteInt16LittleEndian(header[20..22], 1);
        BinaryPrimitives.WriteInt16LittleEndian(header[22..24], channels);
        BinaryPrimitives.WriteInt32LittleEndian(header[24..28], sampleRate);
        BinaryPrimitives.WriteInt32LittleEndian(header[28..32], byteRate);
        BinaryPrimitives.WriteInt16LittleEndian(header[32..34], blockAlign);
        BinaryPrimitives.WriteInt16LittleEndian(header[34..36], bitsPerSample);
        Encoding.ASCII.GetBytes("data", header[36..40]);
        BinaryPrimitives.WriteInt32LittleEndian(header[40..44], dataSizeBytes);
    }

    /// <summary>
    /// Encodes signed 16-bit mono PCM samples into an in-memory WAV byte array.
    /// </summary>
    public static byte[] EncodePcm16MonoWav(ReadOnlySpan<short> samples, int sampleRate = 16000)
    {
        var dataSize = checked(samples.Length * sizeof(short));
        var buffer = new byte[HeaderSizeBytes + dataSize];
        WriteWavHeader(buffer, dataSize, sampleRate, channels: 1, bitsPerSample: 16);

        var offset = HeaderSizeBytes;
        for (var i = 0; i < samples.Length; i++)
        {
            BinaryPrimitives.WriteInt16LittleEndian(buffer.AsSpan(offset, 2), samples[i]);
            offset += 2;
        }

        return buffer;
    }

    /// <summary>
    /// Encodes normalized float32 mono PCM samples in [-1, 1] into an in-memory WAV byte array.
    /// </summary>
    public static byte[] EncodePcm16MonoWav(ReadOnlySpan<float> samples, int sampleRate = 16000)
    {
        var dataSize = checked(samples.Length * sizeof(short));
        var buffer = new byte[HeaderSizeBytes + dataSize];
        WriteWavHeader(buffer, dataSize, sampleRate, channels: 1, bitsPerSample: 16);

        var offset = HeaderSizeBytes;
        for (var i = 0; i < samples.Length; i++)
        {
            var clamped = Math.Clamp(samples[i], -1.0f, 1.0f);
            var pcm = (short)MathF.Round(clamped * 32767.0f);
            BinaryPrimitives.WriteInt16LittleEndian(buffer.AsSpan(offset, 2), pcm);
            offset += 2;
        }

        return buffer;
    }

    /// <summary>
    /// Writes signed 16-bit mono PCM samples to a WAV file on disk.
    /// </summary>
    public static void WritePcm16MonoWavFile(string path, ReadOnlySpan<short> samples, int sampleRate = 16000)
    {
        var dataSize = checked(samples.Length * sizeof(short));
        Span<byte> header = stackalloc byte[HeaderSizeBytes];
        WriteWavHeader(header, dataSize, sampleRate, channels: 1, bitsPerSample: 16);

        using var fs = File.Create(path);
        fs.Write(header);

        Span<byte> sampleBuf = stackalloc byte[2];
        for (var i = 0; i < samples.Length; i++)
        {
            BinaryPrimitives.WriteInt16LittleEndian(sampleBuf, samples[i]);
            fs.Write(sampleBuf);
        }
    }

    /// <summary>
    /// Decodes a 16-bit linear PCM RIFF/WAVE payload into normalized mono float samples.
    /// Multi-channel inputs are averaged to mono.
    /// </summary>
    public static bool TryDecodePcm16Wav(
        ReadOnlySpan<byte> wavBytes,
        out float[] monoSamples,
        out int sampleRate,
        out string? error)
    {
        monoSamples = [];
        sampleRate = 0;
        error = null;

        if (wavBytes.Length < HeaderSizeBytes
            || !wavBytes[..4].SequenceEqual("RIFF"u8)
            || !wavBytes[8..12].SequenceEqual("WAVE"u8))
        {
            error = "Input is not a valid RIFF/WAVE payload.";
            return false;
        }

        short audioFormat = 0;
        short channels = 0;
        short bitsPerSample = 0;
        var foundFmt = false;
        var dataOffset = -1;
        var dataLength = 0;

        var offset = 12;
        while (offset + 8 <= wavBytes.Length)
        {
            var chunkId = wavBytes.Slice(offset, 4);
            var chunkSize = BinaryPrimitives.ReadInt32LittleEndian(wavBytes.Slice(offset + 4, 4));
            offset += 8;

            if (chunkSize < 0 || offset + chunkSize > wavBytes.Length)
            {
                if (chunkId.SequenceEqual("data"u8) && offset < wavBytes.Length)
                {
                    dataOffset = offset;
                    dataLength = wavBytes.Length - offset;
                }
                break;
            }

            if (chunkId.SequenceEqual("fmt "u8))
            {
                if (chunkSize < 16)
                {
                    error = "Invalid WAV fmt chunk size.";
                    return false;
                }

                audioFormat = BinaryPrimitives.ReadInt16LittleEndian(wavBytes.Slice(offset, 2));
                channels = BinaryPrimitives.ReadInt16LittleEndian(wavBytes.Slice(offset + 2, 2));
                sampleRate = BinaryPrimitives.ReadInt32LittleEndian(wavBytes.Slice(offset + 4, 4));
                bitsPerSample = BinaryPrimitives.ReadInt16LittleEndian(wavBytes.Slice(offset + 14, 2));
                foundFmt = true;
            }
            else if (chunkId.SequenceEqual("data"u8))
            {
                dataOffset = offset;
                dataLength = chunkSize;
                break;
            }

            offset += chunkSize + (chunkSize & 1);
        }

        if (!foundFmt || dataOffset < 0)
        {
            error = "WAV payload is missing fmt or data chunks.";
            return false;
        }

        if (audioFormat != 1 || bitsPerSample != 16 || channels < 1 || sampleRate <= 0)
        {
            error = $"Unsupported WAV format (format={audioFormat}, bits={bitsPerSample}, channels={channels}, rate={sampleRate}). Only 16-bit PCM is supported.";
            return false;
        }

        var frameBytes = channels * sizeof(short);
        var frameCount = dataLength / frameBytes;
        monoSamples = new float[frameCount];
        var data = wavBytes.Slice(dataOffset, frameCount * frameBytes);

        for (var i = 0; i < frameCount; i++)
        {
            float sum = 0;
            var frameStart = i * frameBytes;
            for (var ch = 0; ch < channels; ch++)
            {
                var sample = BinaryPrimitives.ReadInt16LittleEndian(data.Slice(frameStart + (ch * 2), 2));
                sum += sample / 32768.0f;
            }

            monoSamples[i] = sum / channels;
        }

        return true;
    }

    /// <summary>
    /// Resamples mono float audio linearly to <paramref name="targetRate"/> when needed.
    /// </summary>
    public static float[] ResampleMonoLinear(ReadOnlySpan<float> input, int sourceRate, int targetRate = 16000)
    {
        if (input.IsEmpty || sourceRate <= 0 || targetRate <= 0 || sourceRate == targetRate)
        {
            return input.ToArray();
        }

        var targetLength = Math.Max(1, (int)Math.Round((double)input.Length * targetRate / sourceRate));
        var output = new float[targetLength];
        var ratio = (double)sourceRate / targetRate;

        for (var i = 0; i < targetLength; i++)
        {
            var srcPos = i * ratio;
            var idx = (int)srcPos;
            var frac = (float)(srcPos - idx);
            var s0 = input[Math.Min(idx, input.Length - 1)];
            var s1 = input[Math.Min(idx + 1, input.Length - 1)];
            output[i] = s0 + ((s1 - s0) * frac);
        }

        return output;
    }
}
