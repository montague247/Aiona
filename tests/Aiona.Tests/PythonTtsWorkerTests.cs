using Aiona.Core.Config;
using Aiona.Core.Domain;
using Aiona.Workers.Contracts;
using Aiona.Workers.Runtime;

namespace Aiona.Tests;

public sealed class PythonTtsWorkerTests
{
    private static string? ResolvePythonExecutable()
    {
        foreach (var candidate in new[] { "python3", "python" })
        {
            var pathEnv = Environment.GetEnvironmentVariable("PATH") ?? string.Empty;
            foreach (var dir in pathEnv.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries))
            {
                var full = Path.Combine(dir, candidate);
                if (File.Exists(full))
                {
                    return full;
                }

                if (OperatingSystem.IsWindows() && File.Exists(full + ".exe"))
                {
                    return full + ".exe";
                }
            }
        }

        return null;
    }

    private static string CreateFakeTtsPackage(string rootDir, string mainScript)
    {
        var pkgDir = Path.Combine(rootDir, "services", "tts");
        Directory.CreateDirectory(pkgDir);
        File.WriteAllText(Path.Combine(pkgDir, "__init__.py"), string.Empty);
        File.WriteAllText(Path.Combine(pkgDir, "__main__.py"), mainScript);
        return rootDir;
    }

    [Fact]
    public async Task SpeakAsync_WritesBomFreeUtf8AndCompletesWithTelemetry()
    {
        var pythonExe = ResolvePythonExecutable();
        if (pythonExe is null)
        {
            return;
        }

        var tmp = Path.Combine(Path.GetTempPath(), $"aiona_tts_proto_{Guid.NewGuid():N}");
        CreateFakeTtsPackage(
            tmp,
            """
            import json
            import sys

            print(json.dumps({"type": "ready", "default_voice": "chatterbox-v3:de"}), flush=True)
            while True:
                raw = sys.stdin.buffer.readline()
                if not raw:
                    break
                if raw.startswith(b"\xef\xbb\xbf"):
                    print(json.dumps({"type": "error", "turn_id": "", "message": "UTF-8 BOM detected on stdin"}), flush=True)
                    continue
                msg = json.loads(raw.decode("utf-8"))
                cmd = msg.get("cmd")
                if cmd == "shutdown":
                    break
                if cmd == "speak":
                    tid = msg.get("turn_id", "")
                    print(json.dumps({
                        "type": "telemetry",
                        "turn_id": tid,
                        "level": 0.45,
                        "dbfs": -16.5,
                        "bands": [0.1] * 24,
                        "speaking": True,
                    }), flush=True)
                    print(json.dumps({
                        "type": "done",
                        "turn_id": tid,
                        "voice": msg.get("voice", "chatterbox-v3:de"),
                        "duration_sec": 1.25,
                        "completed": True,
                    }), flush=True)
            """);

        try
        {
            var opts = new TtsWorkerOptions(tmp, pythonExe, "chatterbox-v3:de");
            await using var worker = new PythonTtsWorker(opts, speakTimeout: TimeSpan.FromSeconds(5));

            CoronaTelemetry? observedTelemetry = null;
            await worker.SpeakAsync(
                new TtsSpeakRequest("turn_bom_test", "Hallo Welt", "chatterbox-v3:de", "de"),
                telemetry => observedTelemetry = telemetry);

            Assert.NotNull(observedTelemetry);
            Assert.True(observedTelemetry!.Speaking);
            Assert.Equal(24, observedTelemetry.FftBands.Length);
        }
        finally
        {
            Directory.Delete(tmp, recursive: true);
        }
    }

    [Fact]
    public async Task SpeakAsync_ForwardsAudioArchiveFlags_AndRecordsArchivePath()
    {
        var pythonExe = ResolvePythonExecutable();
        if (pythonExe is null)
        {
            return;
        }

        var tmp = Path.Combine(Path.GetTempPath(), $"aiona_tts_archive_link_{Guid.NewGuid():N}");
        CreateFakeTtsPackage(
            tmp,
            """
            import argparse
            import json
            import sys

            parser = argparse.ArgumentParser()
            parser.add_argument("--worker", action="store_true")
            parser.add_argument("--default-voice", default="chatterbox-v3:de")
            parser.add_argument("--audio-archive", default="auto")
            parser.add_argument("--archive-dir", default="data/audio_archive")
            parser.add_argument("--node-id", default="local")
            parser.add_argument("--room", default="default")
            args, _ = parser.parse_known_args()

            print(json.dumps({"type": "ready", "default_voice": args.default_voice}), flush=True)
            while True:
                raw = sys.stdin.buffer.readline()
                if not raw:
                    break
                msg = json.loads(raw.decode("utf-8"))
                if msg.get("cmd") == "shutdown":
                    break
                if msg.get("cmd") == "speak":
                    if args.audio_archive != "on":
                        print(json.dumps({"type": "error", "turn_id": msg.get("turn_id", ""), "message": f"Expected on, got {args.audio_archive}"}), flush=True)
                        continue
                    print(json.dumps({
                        "type": "done",
                        "turn_id": msg.get("turn_id", ""),
                        "voice": msg.get("voice", args.default_voice),
                        "duration_sec": 0.8,
                        "completed": True,
                        "audio_archive_path": f"{args.archive_dir}/tts/sample.wav",
                        "meta_archive_path": f"{args.archive_dir}/tts/sample.json",
                    }), flush=True)
            """);

        try
        {
            var aiArchive = new AiArchiveStore(
                new AiArchiveOptions(Enabled: true, ArchiveDirectory: "ai_archive"),
                tmp,
                environmentName: "Development",
                isDevelopment: true);
            var opts = new TtsWorkerOptions(
                RepoRoot: tmp,
                PythonExecutablePath: pythonExe,
                DefaultVoice: "chatterbox-v3:de",
                ArchiveAudio: true,
                ArchiveDirectory: "audio_archive",
                EnvironmentName: "Development",
                NodeId: "desk",
                Room: "office");
            await using var worker = new PythonTtsWorker(opts, speakTimeout: TimeSpan.FromSeconds(5), aiArchive: aiArchive);

            await worker.SpeakAsync(new TtsSpeakRequest("turn_arch_1", "Hallo Welt", "chatterbox-v3:de", "de"));

            var recent = aiArchive.ListRecent(5);
            var ttsRecord = Assert.Single(recent);
            Assert.EndsWith("audio_archive/tts/sample.wav", ttsRecord.AudioArchivePath);
        }
        finally
        {
            Directory.Delete(tmp, recursive: true);
        }
    }

    [Fact]
    public async Task SpeakAsync_TimesOutAndRestartsStalledWorker()
    {
        var pythonExe = ResolvePythonExecutable();
        if (pythonExe is null)
        {
            return;
        }

        var tmp = Path.Combine(Path.GetTempPath(), $"aiona_tts_timeout_{Guid.NewGuid():N}");
        CreateFakeTtsPackage(
            tmp,
            """
            import json
            import sys
            import time

            print(json.dumps({"type": "ready", "default_voice": "chatterbox-v3:de"}), flush=True)
            while True:
                raw = sys.stdin.buffer.readline()
                if not raw:
                    break
                msg = json.loads(raw.decode("utf-8"))
                cmd = msg.get("cmd")
                if cmd == "shutdown":
                    break
                if cmd == "speak":
                    time.sleep(5.0)
            """);

        try
        {
            var opts = new TtsWorkerOptions(tmp, pythonExe, "chatterbox-v3:de");
            await using var worker = new PythonTtsWorker(opts, speakTimeout: TimeSpan.FromMilliseconds(250));

            await Assert.ThrowsAsync<TimeoutException>(() =>
                worker.SpeakAsync(new TtsSpeakRequest("turn_timeout", "Test timeout", "chatterbox-v3:de", "de")));
        }
        finally
        {
            Directory.Delete(tmp, recursive: true);
        }
    }
}
