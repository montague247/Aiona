namespace Aiona.Core.Domain;

/// <summary>Trust tier derived from voice biometrics and step-up verification.</summary>
public enum SpeakerTrustLevel
{
    Guest = 0,
    Verified = 1,
    StepUpVerified = 2
}
