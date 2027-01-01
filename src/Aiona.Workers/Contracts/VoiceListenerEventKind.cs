namespace Aiona.Workers.Contracts;

public enum VoiceListenerEventKind
{
    WakewordDetected = 0,
    SpeechActivity = 1,
    TranscriptReceived = 2,
    ModeChanged = 3
}
