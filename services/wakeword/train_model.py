"""Train custom openWakeWord ONNX wake-word models from a configuration file.

Supports shared global settings alongside language- or region-specific model
profiles (each exporting its own ONNX wake-word file), Piper TTS and Chatterbox
Multilingual V3 neural TTS synthesis (with optional speaker reference prompts and
disk clip caching), MIT room impulse response and ESC-50 background noise
augmentation, real speech/music negative features, multi-stage training with
hard-example mining, and checkpoint averaging.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import hashlib
import inspect
import io
import json
import math
from pathlib import Path
import random
import sys
from typing import Any, Iterable, Optional
import unicodedata
import wave
import zipfile

from huggingface_hub import hf_hub_download, snapshot_download
import numpy as np
import onnx
import openwakeword
import openwakeword.utils
from openwakeword.model import Model as OwwInferenceModel
from openwakeword.utils import AudioFeatures
import requests
from scipy import signal
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import yaml

try:
    from piper_tts import PiperVoice, SynthesisConfig
except ImportError:  # pragma: no cover - legacy package name fallback
    from piper import PiperVoice, SynthesisConfig  # type: ignore[no-redef]


SAMPLE_RATE = 16_000
CLIP_DURATION_SECONDS = 2.0
CLIP_SAMPLES = int(SAMPLE_RATE * CLIP_DURATION_SECONDS)  # 32,000 samples -> (16, 96) embeddings

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVICES_DIR = REPO_ROOT / "services"
if str(SERVICES_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICES_DIR))

from tts.chatterbox_engine import (  # noqa: E402
    CHATTERBOX_SUPPORTED_LANGUAGES,
    ChatterboxEngine,
    is_chatterbox_installed,
    is_chatterbox_v3_cached,
    parse_chatterbox_voice_spec,
)
from tts.speak import CHATTERBOX_FEMALE_PROMPT_SOURCES  # noqa: E402

DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "wakeword_training.json"
DEFAULT_MODELS_DIR = REPO_ROOT / "models" / "wakeword"
DEFAULT_VOICES_DIR = REPO_ROOT / "models" / "piper_voices"
DEFAULT_TRAINING_DIR = REPO_ROOT / "models" / "training"
DEFAULT_CHATTERBOX_DIR = REPO_ROOT / "models" / "chatterbox"

PIPER_VOICES_REPO = "rhasspy/piper-voices"
MIT_RIR_DATASET_REPO = "davidscripka/MIT_environmental_impulse_responses"
OWW_FEATURES_DATASET_REPO = "davidscripka/openwakeword_features"
OWW_VAL_FEATURES_FILENAME = "validation_set_features.npy"
OWW_VAL_TOTAL_HOURS = 11.3
ESC50_ZIP_URL = "https://github.com/karoldvl/ESC-50/archive/refs/heads/master.zip"

GLOBAL_SETTING_KEYS = {
    "models_dir",
    "voices_dir",
    "training_dir",
    "phrase",
    "positive_variants",
    "enabled",
    "max_voices",
    "positive_samples",
    "negative_samples",
    "augmentation_rounds",
    "layer_dim",
    "n_blocks",
    "dropout",
    "epochs",
    "batch_size",
    "lr",
    "max_negative_weight",
    "target_fp_per_hour",
    "skip_external_datasets",
    "seed",
    "chatterbox_mode",
    "chatterbox_cache_dir",
    "chatterbox_device",
    "chatterbox_ratio",
    "chatterbox_max_samples",
    "chatterbox_audio_prompts",
    "chatterbox_female_weight",
    "chatterbox_exaggeration",
    "chatterbox_cfg_weight",
    "chatterbox_temperature",
}

DEFAULT_GLOBALS: dict[str, Any] = {
    "models_dir": "models/wakeword",
    "voices_dir": "models/piper_voices",
    "training_dir": "models/training",
    "phrase": None,
    "positive_variants": None,
    "enabled": True,
    "max_voices": None,
    "positive_samples": 2000,
    "negative_samples": 3000,
    "augmentation_rounds": 6,
    "layer_dim": 128,
    "n_blocks": 2,
    "dropout": 0.1,
    "epochs": 50,
    "batch_size": 128,
    "lr": 3e-4,
    "max_negative_weight": 4.0,
    "target_fp_per_hour": 0.2,
    "skip_external_datasets": False,
    "seed": 42,
    "chatterbox_mode": "auto",
    "chatterbox_cache_dir": "models/chatterbox",
    "chatterbox_device": "auto",
    "chatterbox_ratio": 0.05,
    "chatterbox_max_samples": 120,
    "chatterbox_audio_prompts": ["models/speaker/recordings"],
    "chatterbox_female_weight": 0.75,
    "chatterbox_exaggeration": 0.5,
    "chatterbox_cfg_weight": 0.5,
    "chatterbox_temperature": 0.8,
}

# Language-specific default negative phrases (conversational phrases + similar-sounding words)
DEFAULT_NEGATIVE_PHRASES: dict[str, tuple[str, ...]] = {
    "af": ("fiona", "ilona", "mona", "anna", "goeiemôre", "hoe gaan dit", "baie dankie", "ek weet nie", "totsiens", "wat is die tyd"),
    "ar": ("أيمن", "ليلى", "أهلا", "صباح الخير", "مساء الخير", "كيف حالك", "شكرا جزيلا", "لا أعرف", "مع السلامة", "ما الوقت الآن"),
    "as": ("অন্য", "মোনা", "নমস্কাৰ", "সুপ্ৰভাত", "কেনে আছে", "ধন্যবাদ", "মই নাজানো", "সময় কিমান", "ভাল লাগিল", "আহোঁ"),
    "bg": ("иона", "фиона", "мона", "анна", "добро утро", "как си", "благодаря много", "не знам", "довиждане", "колко е часът"),
    "bn": ("অয়ন", "মোনা", "আন্না", "সুপ্রভাত", "কেমন আছেন", "ধন্যবাদ", "আমি জানি না", "সময় কত", "ভালো আছি", "বিদায়"),
    "ca": ("fiona", "leona", "ramona", "anna", "bon dia", "com estàs", "moltes gràcies", "no ho sé", "fins després", "quina hora és"),
    "cs": ("fiona", "leona", "mona", "anna", "dobré ráno", "jak se máš", "děkuji moc", "nevím", "na shledanou", "kolik je hodin"),
    "cy": ("fiona", "leona", "anna", "bore da", "sut wyt ti", "diolch yn fawr", "dwi ddim yn gwybod", "hwyl fawr", "faint o'r gloch yw hi", "nos da"),
    "da": ("fiona", "leona", "mona", "anna", "godmorgen", "hvordan har du det", "mange tak", "jeg ved det ikke", "farvel", "hvad er klokken"),
    "de": (
        "iona", "fiona", "jona", "leona", "mona", "ramona", "simona", "ilona", "alona", "arona", "verona", "corona",
        "persona", "aorta", "aioli", "majoran", "anna", "johanna", "helena", "elena", "einmal", "einer", "eine",
        "einen", "keine ahnung", "guten morgen", "guten abend", "wie spät ist es", "danke schön", "ja genau",
        "ich weiß nicht", "was gibt es neues", "kannst du mir helfen", "schalte das licht ein", "wie wird das wetter",
        "ich bin zu hause", "auf wiedersehen", "hallo anna", "hey johanna", "was machst du heute", "es ist alles gut",
    ),
    "el": ("ιόνα", "φιόνα", "μόνα", "άννα", "καλημέρα", "τι κάνεις", "ευχαριστώ πολύ", "δεν ξέρω", "αντίο", "τι ώρα είναι"),
    "en": (
        "iona", "fiona", "winona", "savannah", "daytona", "arizona", "persona", "verona", "corona", "aorta", "aioli",
        "i own a", "eye on a", "i don't know", "hello there", "good morning", "thank you very much", "what time is it",
        "never mind", "turn on the lights", "how is the weather", "see you later", "are you listening", "hi anna", "hey hannah",
    ),
    "es": ("fiona", "leona", "ramona", "persona", "corona", "buenos días", "cómo estás", "muchas gracias", "no lo sé", "hasta luego", "qué hora es"),
    "et": ("fiona", "leona", "mona", "anna", "tere hommikust", "kuidas läheb", "tänan väga", "ma ei tea", "head aega", "mis kell on"),
    "eu": ("fiona", "leona", "anna", "egun on", "zer moduz", "eskerrik asko", "ez dakit", "agur", "zer ordu da", "gabon"),
    "fa": ("آوا", "مونا", "آنا", "سلام", "صبح بخیر", "حال شما چطور است", "ممنون", "نمی‌دانم", "خداحافظ", "ساعت چند است"),
    "fi": ("fiona", "leona", "mona", "anna", "hyvää huomenta", "mitä kuuluu", "kiitos paljon", "en tiedä", "näkemiin", "paljonko kello on"),
    "fr": ("fiona", "léona", "mona", "ramona", "persona", "bonjour", "comment ça va", "merci beaucoup", "je ne sais pas", "au revoir", "quelle heure est-il"),
    "gu": ("અયન", "મોના", "સુપ્રભાત", "કેમ છો", "આભાર", "મને ખબર નથી", "સમય શું થયો", "નમસ્તે", "સારું છે", "આવજો"),
    "he": ("יואב", "אילנה", "רונה", "בוקר טוב", "מה שלומך", "תודה רבה", "אני לא יודע", "להתראות", "מה השעה", "לילה טוב"),
    "hi": ("अयान", "मोना", "अन्ना", "नमस्ते", "सुप्रभात", "आप कैसे हैं", "धन्यवाद", "मुझे नहीं पता", "अलविदा", "समय क्या हुआ है"),
    "hu": ("fiona", "leona", "mona", "anna", "jó reggelt", "hogy vagy", "köszönöm szépen", "nem tudom", "viszontlátásra", "hány óra van"),
    "hy": ("աննա", "մոնա", "բարև ձեզ", "բարի լույս", "ինչպես եք", "շնորհակալություն", "չգիտեմ", "ցտեսություն", "ժամը քանիսն է", "ամեն ինչ լավ է"),
    "id": ("fiona", "leona", "mona", "anna", "selamat pagi", "apa kabar", "terima kasih", "saya tidak tahu", "sampai jumpa", "jam berapa sekarang"),
    "is": ("fíóna", "jóna", "móna", "anna", "góðan daginn", "hvernig hefur þú það", "takk kærlega", "ég veit það ekki", "bless", "hvað er klukkan"),
    "it": ("fiona", "leona", "ramona", "persona", "verona", "buongiorno", "come stai", "grazie mille", "non lo so", "arrivederci", "che ore sono"),
    "ja": ("あおい", "あやの", "りおな", "おはよう", "こんにちは", "元気ですか", "ありがとう", "わかりません", "さようなら", "今何時ですか"),
    "ka": ("ანა", "მონა", "ნინო", "გამარჯობა", "დილა მშვიდობისა", "როგორ ხარ", "მადლობა", "არ ვიცი", "ნახვამდის", "რომელი საათია"),
    "kk": ("айна", "дана", "сәлеметсіз бе", "қайырлы таң", "қалыңыз қалай", "рахмет", "мен білмеймін", "сау болыңыз", "сағат неше болды", "бәрі жақсы"),
    "kn": ("ಅಯನ್", "ಮೋನಾ", "ನಮಸ್ಕಾರ", "ಶುಭೋದಯ", "ಹೇಗಿದ್ದೀರಿ", "ಧನ್ಯವಾದಗಳು", "ನನಗೆ ಗೊತ್ತಿಲ್ಲ", "ಸಮಯ ಎಷ್ಟು", "ಹೋಗಿ ಬರುತ್ತೇನೆ", "ಒಳ್ಳೆಯದು"),
    "ko": ("아영", "유나", "수아", "안녕하세요", "좋은 아침입니다", "어떻게 지내세요", "감사합니다", "잘 모르겠어요", "안녕히 계세요", "지금 몇 시예요"),
    "ku": ("arîn", "lîna", "mona", "rojbaş", "tu çawa yî", "spas dikim", "ez nizanim", "bi xatirê te", "saet çend e", "her tişt baş e"),
    "lb": ("fiona", "leona", "mona", "anna", "gudde moien", "wéi geet et", "villmools merci", "ech weess net", "äddi", "wéi vill auer ass et"),
    "lt": ("fiona", "leona", "mona", "ona", "labas rytas", "kaip sekasi", "labai ačiū", "nežinau", "iki pasimatymo", "kiek dabar valandų"),
    "lv": ("fiona", "leona", "mona", "anna", "labrīt", "kā jums klājas", "liels paldies", "es nezinu", "uz redzēšanos", "cik ir pulkstenis"),
    "ml": ("അയൻ", "മോന", "നമസ്കാരം", "സുപ്രഭാതം", "സുഖമാണോ", "നന്ദി", "എനിക്കറിയില്ല", "സമയം എത്രയായി", "വിട", "എല്ലാം നന്നായിരിക്കുന്നു"),
    "mr": ("अयान", "मोना", "नमस्कार", "सुप्रभात", "कसे आहात", "धन्यवाद", "मला माहित नाही", "किती वाजले", "पुन्हा भेटू", "सगळं ठीक आहे"),
    "ne": ("अयान", "मोना", "नमस्ते", "शुभ प्रभात", "कस्तो छ", "धन्यवाद", "मलाई थाहा छैन", "कति बज्यो", "फेरि भेटौँला", "सबै ठीक छ"),
    "nl": ("fiona", "leona", "mona", "anna", "goedemorgen", "hoe gaat het", "dank je wel", "ik weet het niet", "tot ziens", "hoe laat is het"),
    "no": ("fiona", "leona", "mona", "anna", "god morgen", "hvordan går det", "tusen takk", "jeg vet ikke", "ha det bra", "hva er klokka"),
    "or": ("ଅୟନ", "ମୋନା", "ନମସ୍କାର", "ସୁପ୍ରଭାତ", "କେମିତି ଅଛନ୍ତି", "ଧନ୍ୟବାଦ", "ମୁଁ ଜାଣେ ନାହିଁ", "ସମୟ କେତେ", "ବିଦାୟ", "ସବୁ ଭଲ ଅଛି"),
    "pl": ("fiona", "leona", "mona", "anna", "dzień dobry", "jak się masz", "dziękuję bardzo", "nie wiem", "do widzenia", "która jest godzina"),
    "pt": ("fiona", "leona", "ramona", "persona", "bom dia", "como você está", "muito obrigado", "eu não sei", "até logo", "que horas são"),
    "ro": ("fiona", "leona", "mona", "ana", "bună dimineața", "ce mai faci", "mulțumesc mult", "nu știu", "la revedere", "cât este ceasul"),
    "ru": ("фиона", "леона", "мона", "анна", "доброе утро", "как дела", "большое спасибо", "я не знаю", "до свидания", "который час"),
    "si": ("අයන්", "මෝනා", "ආයුබෝවන්", "සුභ උදෑසනක්", "කොහොමද", "බොහොම ස්තූතියි", "මම දන්නේ නැහැ", "වේලාව කීයද", "ගිහින් එන්නම්", "හොඳයි"),
    "sk": ("fiona", "leona", "mona", "anna", "dobré ráno", "ako sa máš", "ďakujem veľmi pekne", "neviem", "dovidenia", "koľko je hodín"),
    "sl": ("fiona", "leona", "mona", "ana", "dobro jutro", "kako si", "najlepša hvala", "ne vem", "nasvidenje", "koliko je ura"),
    "sq": ("fiona", "leona", "mona", "ana", "mirëmëngjes", "si jeni", "faleminderit shumë", "nuk e di", "mirupafshim", "sa është ora"),
    "sr": ("фиона", "леона", "мона", "ана", "добро јутро", "како си", "хвала пуно", "не знам", "довиђења", "колико је сати"),
    "st": ("fiona", "leona", "anna", "dumela", "o phela jwang", "ke a leboha", "ha ke tsebe", "sala hantle", "ke nako mang", "ho lokile"),
    "sv": ("fiona", "leona", "mona", "anna", "god morgon", "hur mår du", "tack så mycket", "jag vet inte", "hej då", "vad är klockan"),
    "sw": ("fiona", "leona", "amina", "habari za asubuhi", "habari yako", "asante sana", "sijui", "kwaheri", "ni saa ngapi", "niko sawa"),
    "ta": ("அயன்", "மோனா", "வணக்கம்", "காலை வணக்கம்", "எப்படி இருக்கிறீர்கள்", "நன்றி", "எனக்கு தெரியாது", "மணி என்ன", "போய் வருகிறேன்", "நல்லது"),
    "te": ("అయాన్", "మోనా", "నమస్కారం", "శుభోదయం", "ఎలా ఉన్నారు", "ధన్యవాదాలు", "నాకు తెలియదు", "సమయం ఎంత అయింది", "మళ్ళీ కలుద్దాం", "బాగుంది"),
    "th": ("อาย", "โมนา", "สวัสดี", "อรุณสวัสดิ์", "สบายดีไหม", "ขอบคุณมาก", "ฉันไม่รู้", "ตอนนี้กี่โมงแล้ว", "ลาก่อน", "ทุกอย่างเรียบร้อย"),
    "tn": ("fiona", "leona", "anna", "dumela", "o tsogile jang", "ke a leboga", "ga ke itse", "tsamaya sentle", "nako ke mang", "go siame"),
    "tr": ("fiona", "leona", "mona", "anna", "günaydın", "nasılsın", "çok teşekkür ederim", "bilmiyorum", "hoşça kal", "saat kaç"),
    "tt": ("айна", "анна", "исәнмесез", "хәерле иртә", "хәлләрегез ничек", "бик зур рәхмәт", "мин белмим", "сау булыгыз", "сәгать ничә", "барысы да яхшы"),
    "uk": ("фіона", "леона", "мона", "анна", "доброго ранку", "як справи", "дуже дякую", "я не знаю", "до побачення", "котра година"),
    "ur": ("ایان", "مونا", "سلام", "صبح بخیر", "آپ کیسے ہیں", "بہت شکریہ", "مجھے نہیں معلوم", "خدا حافظ", "کیا وقت ہوا ہے", "سب ٹھیک ہے"),
    "vi": ("an", "lan", "hoa", "xin chào", "chào buổi sáng", "bạn khỏe không", "cảm ơn rất nhiều", "tôi không biết", "tạm biệt", "bây giờ là mấy giờ"),
    "xh": ("fiona", "leona", "nomsa", "molo", "unjani", "enkosi kakhulu", "andazi", "sala kakuhle", "ngubani ixesha", "kulungile"),
    "zh": ("你好", "早上好", "你怎么样", "非常感谢", "我不知道", "再见", "现在几点了", "没关系", "请帮帮我", "一切都好"),
}


@dataclass(frozen=True)
class LanguageTargetConfig:
    """Resolved language/region configuration for one model training target."""

    code: str
    phrase: str
    weight: float
    voices: tuple[str, ...]
    positive_variants: tuple[str, ...]
    negative_phrases: tuple[str, ...]
    chatterbox_mode: str = "auto"
    chatterbox_ratio: float = 0.05
    chatterbox_max_samples: int = 120
    chatterbox_audio_prompts: tuple[str, ...] = ("models/speaker/recordings",)
    chatterbox_female_weight: float = 0.75
    chatterbox_exaggeration: float = 0.5
    chatterbox_cfg_weight: float = 0.5
    chatterbox_temperature: float = 0.8


@dataclass(frozen=True)
class ModelTrainingSpec:
    """Fully resolved training specification for a single wake-word model."""

    name: str
    enabled: bool
    phrase: str
    output: Path
    models_dir: Path
    voices_dir: Path
    training_dir: Path
    positive_samples: int
    negative_samples: int
    augmentation_rounds: int
    layer_dim: int
    n_blocks: int
    dropout: float
    epochs: int
    batch_size: int
    lr: float
    max_negative_weight: float
    target_fp_per_hour: float
    skip_external_datasets: bool
    seed: int
    languages: tuple[LanguageTargetConfig, ...]
    chatterbox_cache_dir: Path = DEFAULT_CHATTERBOX_DIR
    chatterbox_device: str = "auto"


@dataclass(frozen=True)
class SynthesizedClip:
    """16 kHz mono audio clip labeled with language/region metadata."""

    audio: np.ndarray  # float32 in [-1, 1], 16 kHz
    label: int  # 1 = positive wake phrase, 0 = negative
    language: str  # language/region code or 'noise'


class WakeWordClassifier(nn.Module):
    """openWakeWord-compatible binary DNN classifier."""

    def __init__(
        self,
        input_shape: tuple[int, int] = (16, 96),
        layer_dim: int = 128,
        n_blocks: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_shape = input_shape
        self.flatten = nn.Flatten()
        self.layer1 = nn.Linear(input_shape[0] * input_shape[1], layer_dim)
        self.relu1 = nn.ReLU()
        self.layernorm1 = nn.LayerNorm(layer_dim)
        self.drop1 = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [self._make_block(layer_dim, dropout) for _ in range(n_blocks)]
        )
        self.last_layer = nn.Linear(layer_dim, 1)
        self.last_act = nn.Sigmoid()

    @staticmethod
    def _make_block(layer_dim: int, dropout: float) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(layer_dim, layer_dim),
            nn.ReLU(),
            nn.LayerNorm(layer_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop1(self.layernorm1(self.relu1(self.layer1(self.flatten(x)))))
        for block in self.blocks:
            x = block(x)
        return self.last_act(self.last_layer(x))


def _resolve_repo_path(raw_path: str | Path) -> Path:
    path = Path(raw_path).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def _default_positive_variants(phrase: str) -> tuple[str, ...]:
    base = phrase.strip()
    cap = base[:1].upper() + base[1:] if base else base
    candidates = [base, f"{base}.", f"{base}!", f"{base}?", cap, f"{cap}!"]
    return tuple(dict.fromkeys(c for c in candidates if c))


def _expand_phrase_text(text: str, phrase: str) -> str:
    base = phrase.strip()
    cap = base[:1].upper() + base[1:] if base else base
    return text.replace("{phrase}", base).replace("{Phrase}", cap)


def _expand_phrase_templates(items: Iterable[str], phrase: str) -> tuple[str, ...]:
    expanded = [_expand_phrase_text(item, phrase) for item in items]
    return tuple(dict.fromkeys(val for val in expanded if val))


def _dedupe_extend(base: tuple[str, ...], extra: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys([*base, *extra]))


def _base_language_code(lang_code: str) -> Optional[str]:
    for sep in ("_", "-"):
        if sep in lang_code:
            prefix = lang_code.split(sep, 1)[0]
            if prefix and prefix != lang_code:
                return prefix
    return None


def _normalize_chatterbox_mode(raw_mode: Any) -> str:
    """Normalize chatterbox_mode values ('auto', 'on'/'true', 'off'/'false')."""
    if isinstance(raw_mode, bool):
        return "on" if raw_mode else "off"
    val = str(raw_mode).strip().lower()
    if val in {"auto", ""}:
        return "auto"
    if val in {"on", "true", "1", "yes", "enabled"}:
        return "on"
    if val in {"off", "false", "0", "no", "disabled"}:
        return "off"
    raise ValueError(
        f"Invalid chatterbox_mode '{raw_mode}'. Expected 'auto', 'on'/'true', or 'off'/'false'."
    )


def _resolve_chatterbox_language(lang_code: str) -> Optional[str]:
    """Map a configured language/locale (e.g. 'en_GB', 'de') to a Chatterbox language ID."""
    lower = lang_code.strip().lower()
    if lower in CHATTERBOX_SUPPORTED_LANGUAGES:
        return lower
    base = _base_language_code(lower)
    if base and base in CHATTERBOX_SUPPORTED_LANGUAGES:
        return base
    return None


def _split_language_voices(
    voices: Iterable[str],
) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...]]:
    """Split a voice list into (piper_voice_paths, explicit_chatterbox_specs)."""
    piper_paths: list[str] = []
    cb_specs: list[tuple[str, str]] = []
    for raw in voices:
        parsed = parse_chatterbox_voice_spec(raw)
        if parsed is not None:
            if parsed not in cb_specs:
                cb_specs.append(parsed)
        elif raw not in piper_paths:
            piper_paths.append(raw)
    return tuple(piper_paths), tuple(cb_specs)


def _load_config_file(config_path: Path) -> dict[str, Any]:
    if not config_path.is_file():
        raise FileNotFoundError(f"Training configuration file not found: {config_path}")

    raw_text = config_path.read_text(encoding="utf-8")
    if config_path.suffix.lower() in {".yaml", ".yml"}:
        data = yaml.safe_load(raw_text)
    else:
        data = json.loads(raw_text)

    if not isinstance(data, dict):
        raise ValueError(f"Configuration root must be an object/mapping: {config_path}")
    return data


def _resolve_language_target(
    lang_code: str,
    lang_override: Any,
    base_languages: dict[str, Any],
    global_cfg: dict[str, Any],
    model_entry: dict[str, Any],
    model_phrase: str,
    cli_overrides: Optional[dict[str, Any]] = None,
) -> tuple[LanguageTargetConfig, Optional[float]]:
    if lang_override is None:
        lang_override = {}
    if not isinstance(lang_override, dict):
        raise ValueError(f"Model language override for '{lang_code}' must be an object.")

    base_code = _base_language_code(lang_code)
    preset_chain: list[dict[str, Any]] = []
    if base_code and base_code in base_languages:
        parent_entry = base_languages[base_code]
        if parent_entry is not None:
            if not isinstance(parent_entry, dict):
                raise ValueError(f"Language definition '{base_code}' must be an object.")
            preset_chain.append(parent_entry)

    direct_entry = base_languages.get(lang_code, {})
    if direct_entry is not None:
        if not isinstance(direct_entry, dict):
            raise ValueError(f"Language definition '{lang_code}' must be an object.")
        preset_chain.append(direct_entry)

    cli_overrides = cli_overrides or {}
    cli_phrase = cli_overrides.get("phrase")

    # Phrase inheritance: global -> languages.<base> -> languages.<code> -> model -> model.languages.<code> -> CLI
    resolved_phrase = model_phrase
    phrase_source_level = 3 if model_entry.get("phrase") else 0
    for idx, layer in enumerate(preset_chain, start=1):
        if layer.get("phrase"):
            if not model_entry.get("phrase"):
                resolved_phrase = str(layer["phrase"]).strip()
                phrase_source_level = idx
    if lang_override.get("phrase"):
        resolved_phrase = str(lang_override["phrase"]).strip()
        phrase_source_level = 4
    if cli_phrase is not None:
        resolved_phrase = str(cli_phrase).strip()
        phrase_source_level = 5

    if not resolved_phrase:
        raise ValueError(f"Language '{lang_code}' resolved to an empty 'phrase'.")

    # Weight inheritance: languages.<base> -> languages.<code> -> model.languages.<code> (None if omitted)
    weight: Optional[float] = None
    for layer in [*preset_chain, lang_override]:
        if "weight" in layer and layer["weight"] is not None:
            weight = float(layer["weight"])
            if weight <= 0:
                raise ValueError(f"Weight for language '{lang_code}' must be > 0 (got {weight}).")

    voices_raw: tuple[str, ...] = ()
    for layer in [*preset_chain, lang_override]:
        if "voices" in layer and layer["voices"] is not None:
            raw_voices = layer["voices"]
            if not isinstance(raw_voices, list):
                raise ValueError(f"Language '{lang_code}' voices must be a list.")
            voices_raw = tuple(dict.fromkeys(str(v) for v in raw_voices))
        if "extra_voices" in layer and layer["extra_voices"] is not None:
            raw_extra = layer["extra_voices"]
            if not isinstance(raw_extra, list):
                raise ValueError(f"Language '{lang_code}' extra_voices must be a list.")
            voices_raw = _dedupe_extend(voices_raw, (str(v) for v in raw_extra))
    if not voices_raw:
        raise ValueError(
            f"Language '{lang_code}' must define a non-empty 'voices' list (either globally or per model)."
        )

    max_voices = global_cfg.get("max_voices")
    for layer in [*preset_chain, model_entry, lang_override, cli_overrides]:
        if "max_voices" in layer and layer["max_voices"] is not None:
            max_voices = layer["max_voices"]
    if max_voices is not None:
        max_voices_int = int(max_voices)
        if max_voices_int <= 0:
            raise ValueError(f"max_voices for '{lang_code}' must be > 0 (got {max_voices_int}).")
        voices = voices_raw[:max_voices_int]
    else:
        voices = voices_raw

    # Positive variants inheritance (global -> languages -> model -> model.languages) + extra_positive_variants
    variant_layers: list[tuple[int, dict[str, Any]]] = [(0, global_cfg)]
    for idx, layer in enumerate(preset_chain, start=1):
        variant_layers.append((idx, layer))
    variant_layers.append((3, model_entry))
    variant_layers.append((4, lang_override))

    variants_raw: Optional[list[str]] = None
    variants_level = -1
    for level, layer in variant_layers:
        if "positive_variants" in layer and layer["positive_variants"] is not None:
            raw_val = layer["positive_variants"]
            if not isinstance(raw_val, list) or not raw_val:
                raise ValueError(f"Language '{lang_code}' positive_variants must be a non-empty list.")
            variants_raw = [str(v) for v in raw_val]
            variants_level = level

    if variants_raw is None:
        positive_variants = _default_positive_variants(resolved_phrase)
    else:
        has_template = any("{phrase}" in v or "{Phrase}" in v for v in variants_raw)
        if not has_template and phrase_source_level > variants_level:
            positive_variants = _default_positive_variants(resolved_phrase)
        else:
            positive_variants = _expand_phrase_templates(variants_raw, resolved_phrase)

    for _, layer in variant_layers:
        if "extra_positive_variants" in layer and layer["extra_positive_variants"] is not None:
            raw_extra = layer["extra_positive_variants"]
            if not isinstance(raw_extra, list):
                raise ValueError(f"Language '{lang_code}' extra_positive_variants must be a list.")
            positive_variants = _dedupe_extend(
                positive_variants,
                _expand_phrase_templates((str(v) for v in raw_extra), resolved_phrase),
            )

    # Negative phrases inheritance + additive extra_negative_phrases
    negative_phrases: tuple[str, ...] = ()
    for layer in [global_cfg, *preset_chain, model_entry, lang_override]:
        if "negative_phrases" in layer and layer["negative_phrases"] is not None:
            raw_neg = layer["negative_phrases"]
            if not isinstance(raw_neg, list):
                raise ValueError(f"Language '{lang_code}' negative_phrases must be a list.")
            negative_phrases = _expand_phrase_templates((str(p) for p in raw_neg), resolved_phrase)
        if "extra_negative_phrases" in layer and layer["extra_negative_phrases"] is not None:
            raw_extra_neg = layer["extra_negative_phrases"]
            if not isinstance(raw_extra_neg, list):
                raise ValueError(f"Language '{lang_code}' extra_negative_phrases must be a list.")
            negative_phrases = _dedupe_extend(
                negative_phrases,
                _expand_phrase_templates((str(p) for p in raw_extra_neg), resolved_phrase),
            )

    # Chatterbox TTS inheritance: global -> languages -> model -> model.languages -> CLI
    cb_mode: Any = global_cfg.get("chatterbox_mode", "auto")
    cb_ratio = float(global_cfg.get("chatterbox_ratio", 0.05))
    cb_max_samples = int(global_cfg.get("chatterbox_max_samples", 120))
    cb_prompts_raw = global_cfg.get("chatterbox_audio_prompts") or []
    cb_prompts = [str(p) for p in cb_prompts_raw] if isinstance(cb_prompts_raw, list) else [str(cb_prompts_raw)]
    cb_female_weight = float(global_cfg.get("chatterbox_female_weight", 0.75))
    cb_exaggeration = float(global_cfg.get("chatterbox_exaggeration", 0.5))
    cb_cfg_weight = float(global_cfg.get("chatterbox_cfg_weight", 0.5))
    cb_temperature = float(global_cfg.get("chatterbox_temperature", 0.8))

    for layer in [*preset_chain, model_entry, lang_override, cli_overrides]:
        if layer.get("chatterbox_mode") is not None:
            cb_mode = layer["chatterbox_mode"]
        if layer.get("chatterbox_ratio") is not None:
            cb_ratio = float(layer["chatterbox_ratio"])
        if layer.get("chatterbox_max_samples") is not None:
            cb_max_samples = int(layer["chatterbox_max_samples"])
        if layer.get("chatterbox_audio_prompts") is not None:
            raw_prompts = layer["chatterbox_audio_prompts"]
            cb_prompts = (
                [str(p) for p in raw_prompts]
                if isinstance(raw_prompts, list)
                else [str(raw_prompts)]
            )
        if layer.get("chatterbox_female_weight") is not None:
            cb_female_weight = float(layer["chatterbox_female_weight"])
        if layer.get("chatterbox_exaggeration") is not None:
            cb_exaggeration = float(layer["chatterbox_exaggeration"])
        if layer.get("chatterbox_cfg_weight") is not None:
            cb_cfg_weight = float(layer["chatterbox_cfg_weight"])
        if layer.get("chatterbox_temperature") is not None:
            cb_temperature = float(layer["chatterbox_temperature"])

    cb_mode_norm = _normalize_chatterbox_mode(cb_mode)
    if not (0.0 <= cb_ratio <= 1.0):
        raise ValueError(f"chatterbox_ratio for '{lang_code}' must be in [0.0, 1.0] (got {cb_ratio}).")
    if cb_max_samples < 0:
        raise ValueError(f"chatterbox_max_samples for '{lang_code}' must be >= 0 (got {cb_max_samples}).")
    if not (0.0 <= cb_female_weight <= 1.0):
        raise ValueError(
            f"chatterbox_female_weight for '{lang_code}' must be in [0.0, 1.0] (got {cb_female_weight})."
        )

    return (
        LanguageTargetConfig(
            code=lang_code,
            phrase=resolved_phrase,
            weight=weight if weight is not None else 0.0,
            voices=voices,
            positive_variants=positive_variants,
            negative_phrases=negative_phrases,
            chatterbox_mode=cb_mode_norm,
            chatterbox_ratio=cb_ratio,
            chatterbox_max_samples=cb_max_samples,
            chatterbox_audio_prompts=tuple(dict.fromkeys(p for p in cb_prompts if p.strip())),
            chatterbox_female_weight=cb_female_weight,
            chatterbox_exaggeration=cb_exaggeration,
            chatterbox_cfg_weight=cb_cfg_weight,
            chatterbox_temperature=cb_temperature,
        ),
        weight,
    )


def _distribute_missing_weights(
    model_name: str,
    resolved_langs: list[tuple[LanguageTargetConfig, Optional[float]]],
) -> tuple[LanguageTargetConfig, ...]:
    """Evenly distribute remaining weight (1.0 - sum(explicit)) across languages missing a weight."""
    missing_indices = [idx for idx, (_, weight) in enumerate(resolved_langs) if weight is None]
    if not missing_indices:
        return tuple(cfg for cfg, _ in resolved_langs)

    specified_sum = sum(weight for _, weight in resolved_langs if weight is not None)
    remaining = 1.0 - specified_sum
    if remaining <= 1e-9:
        raise ValueError(
            f"Model '{model_name}': cannot distribute remaining weight among languages without 'weight' "
            f"because explicit weights sum to {specified_sum:.4g} (>= 1.0)."
        )

    each_weight = remaining / len(missing_indices)
    return tuple(
        LanguageTargetConfig(
            code=cfg.code,
            phrase=cfg.phrase,
            weight=each_weight if weight is None else weight,
            voices=cfg.voices,
            positive_variants=cfg.positive_variants,
            negative_phrases=cfg.negative_phrases,
            chatterbox_mode=cfg.chatterbox_mode,
            chatterbox_ratio=cfg.chatterbox_ratio,
            chatterbox_max_samples=cfg.chatterbox_max_samples,
            chatterbox_audio_prompts=cfg.chatterbox_audio_prompts,
            chatterbox_female_weight=cfg.chatterbox_female_weight,
            chatterbox_exaggeration=cfg.chatterbox_exaggeration,
            chatterbox_cfg_weight=cfg.chatterbox_cfg_weight,
            chatterbox_temperature=cfg.chatterbox_temperature,
        )
        for cfg, weight in resolved_langs
    )


def _save_config_file(config_path: Path, data: dict[str, Any]) -> None:
    config_path.parent.mkdir(parents=True, exist_ok=True)
    if config_path.suffix.lower() in {".yaml", ".yml"}:
        text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    else:
        text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    config_path.write_text(text, encoding="utf-8")


def fetch_piper_languages(local_files_only: bool = False) -> tuple[dict[str, dict[str, Any]], int]:
    """Fetch supported Piper language families and regional locales from rhasspy/piper-voices."""
    voices_json_path = hf_hub_download(
        repo_id=PIPER_VOICES_REPO,
        filename="voices.json",
        local_files_only=local_files_only,
    )
    catalog = json.loads(Path(voices_json_path).read_text(encoding="utf-8"))

    quality_rank = {"medium": 0, "low": 1, "high": 2, "x_low": 3}
    best_per_speaker: dict[tuple[str, str], tuple[int, str, str]] = {}

    for voice_info in catalog.values():
        if not isinstance(voice_info, dict):
            continue
        lang_meta = voice_info.get("language") or {}
        locale_code = str(lang_meta.get("code", "")).strip()
        family_code = str(lang_meta.get("family", "")).strip() or _base_language_code(locale_code) or locale_code
        speaker_name = str(voice_info.get("name", "")).strip()
        quality = str(voice_info.get("quality", "")).strip()
        onnx_files = sorted(f for f in (voice_info.get("files") or {}) if f.endswith(".onnx"))
        if not locale_code or not family_code or not onnx_files:
            continue

        rank = quality_rank.get(quality, 99)
        key = (locale_code, speaker_name or onnx_files[0])
        if key not in best_per_speaker or rank < best_per_speaker[key][0]:
            best_per_speaker[key] = (rank, family_code, onnx_files[0])

    family_voices: dict[str, list[str]] = {}
    locale_voices: dict[str, list[str]] = {}
    family_locales: dict[str, set[str]] = {}

    for (locale_code, _), (_, family_code, onnx_rel) in sorted(best_per_speaker.items()):
        family_voices.setdefault(family_code, []).append(onnx_rel)
        locale_voices.setdefault(locale_code, []).append(onnx_rel)
        family_locales.setdefault(family_code, set()).add(locale_code)

    entries: dict[str, dict[str, Any]] = {}
    all_keys = sorted(set(family_voices) | set(locale_voices))
    for code in all_keys:
        if code in family_voices:
            entries[code] = {"voices": sorted(dict.fromkeys(family_voices[code]))}
        else:
            family_code = _base_language_code(code)
            if family_code and len(family_locales.get(family_code, set())) == 1:
                # Single-locale family: region inherits voices from its base family
                entries[code] = {}
            else:
                entries[code] = {"voices": sorted(dict.fromkeys(locale_voices[code]))}

    return entries, len(best_per_speaker)


def update_languages_config(config_path: Path, local_files_only: bool = False) -> tuple[int, int]:
    """Update the 'languages' section of config_path from the Piper voices catalog while preserving overrides."""
    config_data = _load_config_file(config_path) if config_path.is_file() else {}
    existing_langs = config_data.get("languages") or {}
    if not isinstance(existing_langs, dict):
        raise ValueError("'languages' section in config must be an object.")

    catalog_entries, voice_count = fetch_piper_languages(local_files_only=local_files_only)
    updated_langs: dict[str, Any] = {}

    all_codes = sorted(set(catalog_entries) | set(existing_langs))
    for code in all_codes:
        existing_entry = existing_langs.get(code)
        merged_entry: dict[str, Any] = (
            dict(existing_entry) if isinstance(existing_entry, dict) else {}
        )
        if code in catalog_entries:
            if "voices" in catalog_entries[code]:
                merged_entry["voices"] = catalog_entries[code]["voices"]
            else:
                merged_entry.pop("voices", None)
        if not merged_entry.get("negative_phrases") and code in DEFAULT_NEGATIVE_PHRASES:
            merged_entry["negative_phrases"] = list(DEFAULT_NEGATIVE_PHRASES[code])
        updated_langs[code] = merged_entry

    config_data["languages"] = updated_langs
    _save_config_file(config_path, config_data)
    return len(updated_langs), voice_count


def _build_training_specs(
    config_data: dict[str, Any],
    cli_overrides: dict[str, Any],
    selected_model_names: Optional[list[str]] = None,
    include_disabled: bool = False,
) -> list[ModelTrainingSpec]:
    """Merge global settings, language presets, per-model overrides, and CLI flags."""
    global_cfg = dict(DEFAULT_GLOBALS)
    raw_global = config_data.get("global", {})
    if raw_global is not None:
        if not isinstance(raw_global, dict):
            raise ValueError("'global' section in config must be an object.")
        global_cfg.update(raw_global)

    base_languages = config_data.get("languages", {})
    if base_languages is None:
        base_languages = {}
    if not isinstance(base_languages, dict):
        raise ValueError("'languages' section in config must be an object.")

    raw_models = config_data.get("models", [])
    if not isinstance(raw_models, list) or not raw_models:
        raise ValueError("'models' section in config must be a non-empty list.")

    selected_set = set(selected_model_names) if selected_model_names else None
    resolved_entries: list[tuple[dict[str, Any], dict[str, Any], str, str, str]] = []
    all_names: set[str] = set()

    for entry in raw_models:
        if not isinstance(entry, dict):
            raise ValueError("Each item in 'models' must be an object.")

        raw_name = str(entry.get("name", "")).strip()
        if not raw_name:
            raise ValueError("Each model entry must define a non-empty 'name'.")

        merged = dict(global_cfg)
        for key in GLOBAL_SETTING_KEYS:
            if key in entry and entry[key] is not None:
                merged[key] = entry[key]
        for key, value in cli_overrides.items():
            if value is not None and key != "output":
                merged[key] = value

        raw_phrase = merged.get("phrase")
        has_phrase = raw_phrase is not None and bool(str(raw_phrase).strip())
        if "{phrase}" in raw_name or "{Phrase}" in raw_name:
            if not has_phrase:
                raise ValueError(
                    f"Model '{raw_name}' uses a '{{phrase}}' template, so 'phrase' must be set "
                    "in 'global', on the model, or via '--phrase'."
                )
            phrase = str(raw_phrase).strip()
            name = _expand_phrase_text(raw_name, phrase).strip()
        else:
            name = raw_name
            phrase = str(raw_phrase).strip() if has_phrase else name

        if not name:
            raise ValueError("Each model entry must resolve to a non-empty 'name'.")

        all_names.add(name)
        all_names.add(raw_name)
        resolved_entries.append((entry, merged, raw_name, name, phrase))

    if selected_set is not None:
        unknown = sorted(selected_set - all_names)
        if unknown:
            configured = sorted({name for _, _, _, name, _ in resolved_entries})
            raise ValueError(
                f"Unknown model(s) requested: {', '.join(unknown)}. "
                f"Available in config: {', '.join(configured)}"
            )

    specs: list[ModelTrainingSpec] = []
    for entry, merged, raw_name, name, phrase in resolved_entries:
        enabled = True if merged.get("enabled") is None else bool(merged.get("enabled"))

        if selected_set is not None:
            if name not in selected_set and raw_name not in selected_set:
                continue
        elif not include_disabled and not enabled:
            continue

        models_dir = _resolve_repo_path(merged["models_dir"])
        voices_dir = _resolve_repo_path(merged["voices_dir"])
        training_dir = _resolve_repo_path(merged["training_dir"])

        if cli_overrides.get("output") is not None:
            output_path = _resolve_repo_path(_expand_phrase_text(str(cli_overrides["output"]), phrase))
        elif entry.get("output"):
            output_path = _resolve_repo_path(_expand_phrase_text(str(entry["output"]), phrase))
        else:
            output_path = models_dir / f"{name}.onnx"

        model_langs_raw = entry.get("languages")
        if not isinstance(model_langs_raw, dict) or not model_langs_raw:
            raise ValueError(f"Model '{name}' must define a non-empty 'languages' mapping.")

        resolved_langs = [
            _resolve_language_target(
                lang_code=lang_code,
                lang_override=lang_override,
                base_languages=base_languages,
                global_cfg=global_cfg,
                model_entry=entry,
                model_phrase=phrase,
                cli_overrides=cli_overrides,
            )
            for lang_code, lang_override in model_langs_raw.items()
        ]
        languages = _distribute_missing_weights(name, resolved_langs)

        chatterbox_cache_dir = _resolve_repo_path(
            merged.get("chatterbox_cache_dir") or DEFAULT_CHATTERBOX_DIR
        )
        chatterbox_device = str(merged.get("chatterbox_device") or "auto").strip() or "auto"

        specs.append(
            ModelTrainingSpec(
                name=name,
                enabled=enabled,
                phrase=phrase,
                output=output_path,
                models_dir=models_dir,
                voices_dir=voices_dir,
                training_dir=training_dir,
                positive_samples=int(merged["positive_samples"]),
                negative_samples=int(merged["negative_samples"]),
                augmentation_rounds=int(merged["augmentation_rounds"]),
                layer_dim=int(merged["layer_dim"]),
                n_blocks=int(merged["n_blocks"]),
                dropout=float(merged["dropout"]),
                epochs=int(merged["epochs"]),
                batch_size=int(merged["batch_size"]),
                lr=float(merged["lr"]),
                max_negative_weight=float(merged["max_negative_weight"]),
                target_fp_per_hour=float(merged["target_fp_per_hour"]),
                skip_external_datasets=bool(merged["skip_external_datasets"]),
                seed=int(merged["seed"]),
                languages=languages,
                chatterbox_cache_dir=chatterbox_cache_dir,
                chatterbox_device=chatterbox_device,
            )
        )

    if cli_overrides.get("output") is not None and len(specs) > 1:
        raise ValueError("--output can only be used when training a single model (use --model NAME).")
    if not specs:
        raise ValueError("No enabled models matched the selection.")
    return specs


def _ensure_shared_oww_models(models_dir: Path) -> tuple[Path, Path]:
    """Ensure melspectrogram.onnx and embedding_model.onnx exist in models_dir."""
    models_dir.mkdir(parents=True, exist_ok=True)
    for feature_model in openwakeword.FEATURE_MODELS.values():
        onnx_url = feature_model["download_url"].replace(".tflite", ".onnx")
        target = models_dir / onnx_url.split("/")[-1]
        if not target.is_file():
            openwakeword.utils.download_file(onnx_url, str(models_dir))

    for vad_model in openwakeword.VAD_MODELS.values():
        url = vad_model["download_url"]
        target = models_dir / url.split("/")[-1]
        if not target.is_file():
            openwakeword.utils.download_file(url, str(models_dir))

    melspec = models_dir / "melspectrogram.onnx"
    embedding = models_dir / "embedding_model.onnx"
    if not melspec.is_file() or not embedding.is_file():
        raise FileNotFoundError(
            f"Missing shared openWakeWord ONNX models in {models_dir}"
        )
    return melspec, embedding


def _read_wav_as_float32_16k(path: Path) -> np.ndarray:
    """Load a PCM WAV file and convert it to mono 16 kHz float32 in [-1, 1]."""
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        orig_sr = wf.getframerate()
        frames = wf.readframes(wf.getnframes())

    if sample_width == 2:
        audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 4:
        audio = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sample_width == 1:
        audio = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        return np.empty(0, dtype=np.float32)

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    if orig_sr != SAMPLE_RATE and audio.size > 0:
        gcd = math.gcd(orig_sr, SAMPLE_RATE)
        audio = signal.resample_poly(audio, SAMPLE_RATE // gcd, orig_sr // gcd).astype(np.float32)

    return audio.astype(np.float32)


def _load_mit_rirs(training_dir: Path, skip_download: bool) -> list[np.ndarray]:
    """Download and load MIT environmental room impulse responses (16 kHz WAVs)."""
    rir_dir = training_dir / "mit_rirs"
    wav_files = (
        sorted(p for p in rir_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".wav")
        if rir_dir.is_dir()
        else []
    )

    if not wav_files and not skip_download:
        rir_dir.mkdir(parents=True, exist_ok=True)
        print("Downloading MIT environmental impulse responses...", flush=True)
        try:
            snapshot_download(
                repo_id=MIT_RIR_DATASET_REPO,
                repo_type="dataset",
                allow_patterns=["*.wav", "*.WAV", "**/*.wav", "**/*.WAV"],
                local_dir=str(rir_dir),
            )
            wav_files = sorted(
                p for p in rir_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".wav"
            )
        except Exception as exc:
            print(f"Warning: could not download MIT RIR dataset ({exc}); using synthetic RIRs.", flush=True)

    rirs: list[np.ndarray] = []
    for wav_path in wav_files:
        try:
            rir = _read_wav_as_float32_16k(wav_path)
            if rir.size > 0:
                energy = float(np.sqrt(np.sum(rir**2)))
                if energy > 1e-6:
                    rirs.append((rir / energy).astype(np.float32))
        except (wave.Error, EOFError, ValueError):
            continue

    print(f"Loaded {len(rirs)} room impulse response(s).", flush=True)
    return rirs


def _load_esc50_backgrounds(training_dir: Path, skip_download: bool) -> list[np.ndarray]:
    """Download and load ESC-50 environmental audio clips as 16 kHz background noise."""
    esc_dir = training_dir / "esc50"
    audio_dir = esc_dir / "ESC-50-master" / "audio"
    wav_files = sorted(audio_dir.glob("*.wav")) if audio_dir.is_dir() else []

    if not wav_files and not skip_download:
        esc_dir.mkdir(parents=True, exist_ok=True)
        zip_path = esc_dir / "esc50.zip"
        try:
            if not zip_path.is_file():
                print("Downloading ESC-50 environmental background noise dataset (~600 MB)...", flush=True)
                with requests.get(ESC50_ZIP_URL, stream=True, timeout=60) as resp:
                    resp.raise_for_status()
                    total = int(resp.headers.get("content-length", 0))
                    bar = tqdm(total=total, unit="iB", unit_scale=True, desc="ESC-50")
                    with open(zip_path, "wb") as fh:
                        for chunk in resp.iter_content(chunk_size=1024 * 1024):
                            fh.write(chunk)
                            bar.update(len(chunk))
                    bar.close()

            print("Extracting ESC-50 audio clips...", flush=True)
            with zipfile.ZipFile(zip_path, "r") as zf:
                members = [m for m in zf.namelist() if m.startswith("ESC-50-master/audio/") and m.endswith(".wav")]
                zf.extractall(esc_dir, members=members)
            wav_files = sorted(audio_dir.glob("*.wav"))
        except Exception as exc:
            print(f"Warning: could not download/extract ESC-50 ({exc}); using synthetic noise.", flush=True)

    clips: list[np.ndarray] = []
    if wav_files:
        for wav_path in tqdm(wav_files, desc="Loading ESC-50 backgrounds"):
            try:
                audio = _read_wav_as_float32_16k(wav_path)
                rms = float(np.sqrt(np.mean(audio**2))) if audio.size > 0 else 0.0
                if audio.size >= CLIP_SAMPLES and rms > 1e-4:
                    clips.append(audio)
            except (wave.Error, EOFError, ValueError):
                continue

    print(f"Loaded {len(clips)} ESC-50 background noise clip(s).", flush=True)
    return clips


def _load_real_fp_features(
    training_dir: Path,
    skip_download: bool,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Download validation_set_features.npy (11.3 hrs speech+music) and split into train/val windows."""
    feat_path = training_dir / OWW_VAL_FEATURES_FILENAME
    if not feat_path.is_file() and not skip_download:
        training_dir.mkdir(parents=True, exist_ok=True)
        print("Downloading openWakeWord real speech/music validation features (~185 MB)...", flush=True)
        try:
            hf_hub_download(
                repo_id=OWW_FEATURES_DATASET_REPO,
                repo_type="dataset",
                filename=OWW_VAL_FEATURES_FILENAME,
                local_dir=str(training_dir),
            )
        except Exception as exc:
            print(f"Warning: could not download {OWW_VAL_FEATURES_FILENAME} ({exc}).", flush=True)
            return None, None

    if not feat_path.is_file():
        return None, None

    raw = np.load(str(feat_path), mmap_mode="r")
    if raw.ndim != 2 or raw.shape[0] <= 32:
        return None, None

    split_idx = int(raw.shape[0] * 0.70)
    train_raw = raw[:split_idx]
    val_raw = raw[split_idx:]

    train_windows = np.lib.stride_tricks.sliding_window_view(train_raw, (16, 96))[::4, 0, :, :]
    val_windows = np.lib.stride_tricks.sliding_window_view(val_raw, (16, 96))[:, 0, :, :]

    print(
        f"Loaded real background features: {train_windows.shape[0]} train windows, "
        f"{val_windows.shape[0]} FP validation windows.",
        flush=True,
    )
    return np.asarray(train_windows, dtype=np.float32), np.asarray(val_windows, dtype=np.float32)


def _download_piper_voice(voice_rel_path: str, voices_dir: Path) -> Path:
    """Download a Piper .onnx voice and its .onnx.json config from Hugging Face if missing."""
    voices_dir.mkdir(parents=True, exist_ok=True)
    onnx_local = voices_dir / voice_rel_path
    json_local = voices_dir / f"{voice_rel_path}.json"

    if not onnx_local.is_file():
        onnx_local = Path(
            hf_hub_download(
                repo_id=PIPER_VOICES_REPO,
                filename=voice_rel_path,
                local_dir=str(voices_dir),
            )
        )
    if not json_local.is_file():
        hf_hub_download(
            repo_id=PIPER_VOICES_REPO,
            filename=f"{voice_rel_path}.json",
            local_dir=str(voices_dir),
        )
    return onnx_local


def _load_piper_voices(
    voice_paths: Iterable[str],
    voices_dir: Path,
    label: str,
    voice_cache: dict[Path, PiperVoice],
) -> list[PiperVoice]:
    voices: list[PiperVoice] = []
    for rel_path in voice_paths:
        local_path = _download_piper_voice(rel_path, voices_dir)
        cached = voice_cache.get(local_path)
        if cached is None:
            print(f"Loading {label} Piper voice: {rel_path}", flush=True)
            cached = PiperVoice.load(str(local_path))
            voice_cache[local_path] = cached
        voices.append(cached)
    return voices


def _normalize_phonemes_for_voice(
    phonemes: list[str],
    phoneme_id_map: dict[str, list[int]],
) -> list[str]:
    """Recompose NFD combining marks (e.g. 'c' + '\\u0327' -> 'ç') when the voice map expects NFC."""
    normalized: list[str] = []
    for phoneme in phonemes:
        if (
            normalized
            and len(phoneme) == 1
            and unicodedata.combining(phoneme)
            and phoneme not in phoneme_id_map
        ):
            combined = unicodedata.normalize("NFC", normalized[-1] + phoneme)
            if combined in phoneme_id_map:
                normalized[-1] = combined
                continue
        normalized.append(phoneme)
    return normalized


def _resample_to_16k(audio: np.ndarray, orig_sr: int) -> np.ndarray:
    """Resample mono float32 audio from orig_sr to SAMPLE_RATE (16 kHz)."""
    if orig_sr != SAMPLE_RATE and audio.size > 0:
        gcd = math.gcd(orig_sr, SAMPLE_RATE)
        audio = signal.resample_poly(audio, SAMPLE_RATE // gcd, orig_sr // gcd).astype(np.float32)
    return audio.astype(np.float32)


def _write_pcm16_wav(path: Path, audio: np.ndarray) -> None:
    """Write normalized mono 16 kHz float32 audio to a 16-bit PCM WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(audio, -0.999, 0.999) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


def _discover_chatterbox_prompts(prompt_specs: Iterable[str]) -> list[Optional[Path]]:
    """Collect optional speaker prompt WAV paths alongside the default neutral voice (None)."""
    prompts: list[Optional[Path]] = [None]
    seen: set[Path] = set()
    for raw in prompt_specs:
        candidate = _resolve_repo_path(raw)
        if candidate.is_file() and candidate.suffix.lower() in {".wav", ".WAV"}:
            if candidate not in seen:
                seen.add(candidate)
                prompts.append(candidate)
        elif candidate.is_dir():
            for wav_path in sorted(candidate.rglob("*.wav")):
                if wav_path not in seen:
                    try:
                        with wave.open(str(wav_path), "rb") as wf:
                            if wf.getnframes() / max(1, wf.getframerate()) < 0.6:
                                continue
                    except (wave.Error, EOFError):
                        continue
                    seen.add(wav_path)
                    prompts.append(wav_path)
    return prompts


def _ensure_chatterbox_female_prompts(
    cb_lang: str,
    chatterbox_cache_dir: Path,
    voices_dir: Path,
    voice_cache: dict[Path, PiperVoice],
) -> list[Path]:
    """Ensure female reference WAVs exist in chatterbox_cache_dir/female_prompts from cached Piper voices."""
    prompts_dir = chatterbox_cache_dir / "female_prompts"
    sources = CHATTERBOX_FEMALE_PROMPT_SOURCES.get(
        cb_lang, CHATTERBOX_FEMALE_PROMPT_SOURCES["default"]
    )
    female_wavs: list[Path] = []
    for rel_voice, sample_text in sources:
        local_onnx = voices_dir / rel_voice
        stem = Path(rel_voice).stem
        out_wav = prompts_dir / f"{cb_lang}_{stem}.wav"
        if out_wav.is_file() and out_wav.stat().st_size > 4096:
            female_wavs.append(out_wav)
            continue
        if not local_onnx.is_file():
            continue
        cached_voice = voice_cache.get(local_onnx)
        if cached_voice is None:
            cached_voice = PiperVoice.load(str(local_onnx))
            voice_cache[local_onnx] = cached_voice
        audio = _synthesize_piper_audio(
            voice=cached_voice,
            text=sample_text,
            length_scale=1.0,
            noise_scale=0.667,
            noise_w_scale=0.8,
        )
        if audio.size >= int(1.0 * SAMPLE_RATE):
            _write_pcm16_wav(out_wav, audio)
            female_wavs.append(out_wav)
    return female_wavs


def _build_chatterbox_prompt_pool(
    cb_lang: str,
    female_weight: float,
    prompt_specs: Iterable[str],
    chatterbox_cache_dir: Path,
    voices_dir: Path,
    voice_cache: dict[Path, PiperVoice],
) -> list[Optional[Path]]:
    """Build an interleaved prompt pool weighted toward female voices when available."""
    general = _discover_chatterbox_prompts(prompt_specs)
    female = (
        _ensure_chatterbox_female_prompts(cb_lang, chatterbox_cache_dir, voices_dir, voice_cache)
        if female_weight > 0.0
        else []
    )
    if not female:
        return general
    if female_weight >= 1.0:
        return list(female)

    # Interleave female and general prompts across a 20-slot cycle matching female_weight.
    female_slots = max(1, min(19, int(round(female_weight * 20))))
    general_slots = 20 - female_slots
    pool: list[Optional[Path]] = []
    f_idx = 0
    g_idx = 0
    total = max(female_slots, len(female)) + max(general_slots, len(general))
    for i in range(total):
        if ((i * female_slots) % 20) < female_slots:
            pool.append(female[f_idx % len(female)])
            f_idx += 1
        else:
            pool.append(general[g_idx % len(general)])
            g_idx += 1
    return pool


def _resolve_chatterbox_target(
    lang: LanguageTargetConfig,
    explicit_specs: tuple[tuple[str, str], ...],
    chatterbox_cache_dir: Path,
    has_piper: bool,
) -> Optional[tuple[str, str]]:
    """Return (t3_model, chatterbox_lang_id) when Chatterbox should synthesize clips for lang."""
    mode = "on" if explicit_specs and lang.chatterbox_mode == "auto" else lang.chatterbox_mode
    if mode == "off" or lang.chatterbox_ratio <= 0.0:
        if not has_piper:
            raise ValueError(
                f"Language '{lang.code}' has no Piper voices and Chatterbox is disabled."
            )
        return None

    if explicit_specs:
        t3_model, cb_lang = explicit_specs[0]
    else:
        resolved_lang = _resolve_chatterbox_language(lang.code)
        if resolved_lang is None:
            if mode == "on" and not has_piper:
                raise ValueError(
                    f"Language '{lang.code}' is not supported by Chatterbox Multilingual V3 and has no Piper voices."
                )
            return None
        t3_model, cb_lang = "v3", resolved_lang

    installed = is_chatterbox_installed()
    cached = is_chatterbox_v3_cached(chatterbox_cache_dir) if t3_model == "v3" else True
    if mode == "auto":
        if not (installed and cached):
            return None
        return t3_model, cb_lang

    # Explicit mode == "on"
    if not installed:
        raise RuntimeError(
            f"Chatterbox requested for '{lang.code}', but chatterbox-tts is not installed in the active .venv."
        )
    return t3_model, cb_lang


def _plan_chatterbox_counts(
    lang: LanguageTargetConfig,
    pos_count: int,
    neg_count: int,
    has_piper: bool,
    has_chatterbox: bool,
) -> tuple[int, int]:
    """Return (cb_pos_count, cb_neg_count) for a language target."""
    if not has_chatterbox:
        return 0, 0
    if not has_piper:
        return pos_count, neg_count

    ratio = max(0.0, min(1.0, lang.chatterbox_ratio))
    if ratio <= 0.0:
        return 0, 0

    cb_pos = int(round(pos_count * ratio)) if pos_count > 0 else 0
    cb_neg = int(round(neg_count * ratio)) if neg_count > 0 else 0
    if pos_count > 0 and cb_pos == 0:
        cb_pos = 1
    if neg_count > 0 and cb_neg == 0:
        cb_neg = 1

    cap = lang.chatterbox_max_samples
    if cap > 0 and (cb_pos + cb_neg) > cap:
        if pos_count > 0 and neg_count > 0:
            cb_pos = min(cb_pos, max(1, cap // 2))
            cb_neg = min(cb_neg, max(0, cap - cb_pos))
        elif pos_count > 0:
            cb_pos = min(cb_pos, cap)
        else:
            cb_neg = min(cb_neg, cap)

    return min(cb_pos, pos_count), min(cb_neg, neg_count)


def _synthesize_piper_audio(
    voice: PiperVoice,
    text: str,
    length_scale: float,
    noise_scale: float,
    noise_w_scale: float,
    speaker_id: Optional[int] = None,
) -> np.ndarray:
    """Synthesize a phrase with Piper and return normalized 16 kHz float32 mono audio."""
    syn_config = SynthesisConfig(
        speaker_id=speaker_id,
        length_scale=length_scale,
        noise_scale=noise_scale,
        noise_w_scale=noise_w_scale,
        normalize_audio=True,
    )

    if hasattr(voice, "phonemize") and hasattr(voice, "phonemes_to_ids") and hasattr(voice, "phoneme_ids_to_audio"):
        chunks: list[np.ndarray] = []
        phoneme_id_map = getattr(voice.config, "phoneme_id_map", {}) or {}
        for sentence_phonemes in voice.phonemize(text):
            if not sentence_phonemes:
                continue
            norm_phonemes = _normalize_phonemes_for_voice(sentence_phonemes, phoneme_id_map)
            phoneme_ids = voice.phonemes_to_ids(norm_phonemes)
            audio_result = voice.phoneme_ids_to_audio(phoneme_ids, syn_config)
            chunk = audio_result[0] if isinstance(audio_result, tuple) else audio_result
            chunks.append(np.asarray(chunk, dtype=np.float32))
        audio = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)
        orig_sr = int(voice.config.sample_rate)
    else:
        buf = io.BytesIO()
        sig = inspect.signature(voice.synthesize_wav)
        with wave.open(buf, "wb") as wav_file:
            if "syn_config" in sig.parameters:
                voice.synthesize_wav(text, wav_file, syn_config=syn_config)
            else:
                voice.synthesize_wav(
                    text,
                    wav_file,
                    length_scale=length_scale,
                    noise_scale=noise_scale,
                    noise_w=noise_w_scale,
                )

        buf.seek(0)
        with wave.open(buf, "rb") as wav_file:
            orig_sr = wav_file.getframerate()
            pcm = np.frombuffer(wav_file.readframes(wav_file.getnframes()), dtype=np.int16)
        audio = pcm.astype(np.float32) / 32768.0

    return _trim_silence(_resample_to_16k(audio, orig_sr))


def _synthesize_chatterbox_audio(
    engine: ChatterboxEngine,
    text: str,
    language_id: str,
    t3_model: str,
    clip_cache_dir: Path,
    audio_prompt_path: Optional[Path],
    exaggeration: float,
    cfg_weight: float,
    temperature: float,
    slot_idx: int,
) -> np.ndarray:
    """Synthesize (or load cached) 16 kHz float32 mono speech via Chatterbox Multilingual TTS."""
    prompt_key = audio_prompt_path.name if audio_prompt_path is not None else "default"
    digest = hashlib.sha256(
        (
            f"{t3_model}|{language_id}|{text}|{prompt_key}|"
            f"{exaggeration:.2f}|{cfg_weight:.2f}|{temperature:.2f}|{slot_idx}"
        ).encode("utf-8")
    ).hexdigest()
    cached_wav = clip_cache_dir / f"{digest}.wav"
    if cached_wav.is_file():
        try:
            loaded = _read_wav_as_float32_16k(cached_wav)
            if loaded.size >= int(0.15 * SAMPLE_RATE):
                return loaded
        except (wave.Error, EOFError, ValueError):
            pass

    audio, orig_sr = engine.synthesize(
        text=text,
        language_id=language_id,
        audio_prompt_path=audio_prompt_path,
        exaggeration=exaggeration,
        cfg_weight=cfg_weight,
        temperature=temperature,
    )
    trimmed = _trim_silence(_resample_to_16k(audio, orig_sr))
    if trimmed.size >= int(0.15 * SAMPLE_RATE):
        _write_pcm16_wav(cached_wav, trimmed)
    return trimmed


def _trim_silence(audio: np.ndarray, threshold: float = 0.01) -> np.ndarray:
    """Trim leading and trailing silence while retaining a small natural margin."""
    if audio.size == 0:
        return audio
    mask = np.abs(audio) > threshold
    if not np.any(mask):
        return audio
    indices = np.flatnonzero(mask)
    pad = int(0.04 * SAMPLE_RATE)
    start = max(0, int(indices[0]) - pad)
    end = min(audio.size, int(indices[-1]) + pad + 1)
    trimmed = audio[start:end]
    peak = float(np.max(np.abs(trimmed)))
    if peak > 1e-6:
        trimmed = trimmed / peak
    return trimmed.astype(np.float32)


def _allocate_counts(total: int, languages: tuple[LanguageTargetConfig, ...]) -> dict[str, int]:
    """Allocate integer clip counts across languages proportionally to their weights."""
    total_weight = sum(lang.weight for lang in languages)
    raw = [(lang.code, total * (lang.weight / total_weight)) for lang in languages]
    counts = {code: int(math.floor(val)) for code, val in raw}
    remainder = total - sum(counts.values())
    for code, val in sorted(raw, key=lambda item: item[1] - math.floor(item[1]), reverse=True):
        if remainder <= 0:
            break
        counts[code] += 1
        remainder -= 1
    return counts


def _generate_base_tts_clips(
    spec: ModelTrainingSpec,
    voices_by_lang: dict[str, list[PiperVoice]],
    chatterbox_by_lang: dict[str, tuple[ChatterboxEngine, str, str, list[Optional[Path]]]],
    rng: random.Random,
) -> list[SynthesizedClip]:
    """Synthesize positive and negative speech clips via Piper and optional Chatterbox TTS."""
    clips: list[SynthesizedClip] = []
    length_scales = (0.74, 0.85, 0.94, 1.0, 1.08, 1.18, 1.32)
    noise_scales = (0.45, 0.60, 0.667, 0.80, 0.92)
    noise_w_scales = (0.50, 0.70, 0.85, 1.0)
    clip_cache_dir = spec.training_dir / "chatterbox_cache"

    pos_counts = _allocate_counts(spec.positive_samples, spec.languages)
    neg_counts = _allocate_counts(spec.negative_samples, spec.languages)

    def synthesize_piper_batch(
        voices: list[PiperVoice],
        phrases: tuple[str, ...],
        count: int,
        label: int,
        language: str,
        desc: str,
    ) -> None:
        if count <= 0 or not voices or not phrases:
            return
        for idx in tqdm(range(count), desc=desc):
            voice = voices[idx % len(voices)]
            phrase = phrases[idx % len(phrases)]
            num_speakers = int(getattr(getattr(voice, "config", None), "num_speakers", 1) or 1)
            speaker_id = rng.randrange(num_speakers) if num_speakers > 1 else None
            audio = _synthesize_piper_audio(
                voice=voice,
                text=phrase,
                length_scale=rng.choice(length_scales),
                noise_scale=rng.choice(noise_scales),
                noise_w_scale=rng.choice(noise_w_scales),
                speaker_id=speaker_id,
            )
            if audio.size >= int(0.15 * SAMPLE_RATE):
                clips.append(SynthesizedClip(audio=audio, label=label, language=language))

    def synthesize_chatterbox_batch(
        lang_cfg: LanguageTargetConfig,
        phrases: tuple[str, ...],
        count: int,
        label: int,
        desc: str,
    ) -> None:
        entry = chatterbox_by_lang.get(lang_cfg.code)
        if count <= 0 or entry is None or not phrases:
            return
        engine, t3_model, cb_lang, prompts = entry
        exags = (
            max(0.25, lang_cfg.chatterbox_exaggeration - 0.15),
            lang_cfg.chatterbox_exaggeration,
            min(0.95, lang_cfg.chatterbox_exaggeration + 0.20),
        )
        cfgs = (
            max(0.25, lang_cfg.chatterbox_cfg_weight - 0.15),
            lang_cfg.chatterbox_cfg_weight,
            min(0.85, lang_cfg.chatterbox_cfg_weight + 0.15),
        )
        temps = (
            max(0.45, lang_cfg.chatterbox_temperature - 0.15),
            lang_cfg.chatterbox_temperature,
            min(1.10, lang_cfg.chatterbox_temperature + 0.15),
        )
        prompt_pool = prompts or [None]
        for idx in tqdm(range(count), desc=desc):
            phrase = phrases[idx % len(phrases)]
            prompt_path = prompt_pool[idx % len(prompt_pool)]
            audio = _synthesize_chatterbox_audio(
                engine=engine,
                text=phrase,
                language_id=cb_lang,
                t3_model=t3_model,
                clip_cache_dir=clip_cache_dir,
                audio_prompt_path=prompt_path,
                exaggeration=exags[idx % len(exags)],
                cfg_weight=cfgs[(idx // len(exags)) % len(cfgs)],
                temperature=temps[(idx // (len(exags) * len(cfgs))) % len(temps)],
                slot_idx=idx,
            )
            if audio.size >= int(0.15 * SAMPLE_RATE):
                clips.append(SynthesizedClip(audio=audio, label=label, language=lang_cfg.code))

    for lang in spec.languages:
        voices = voices_by_lang.get(lang.code, [])
        cb_entry = chatterbox_by_lang.get(lang.code)
        total_pos = pos_counts[lang.code]
        total_neg = neg_counts[lang.code]
        cb_pos, cb_neg = _plan_chatterbox_counts(
            lang=lang,
            pos_count=total_pos,
            neg_count=total_neg,
            has_piper=bool(voices),
            has_chatterbox=cb_entry is not None,
        )
        synthesize_piper_batch(
            voices,
            lang.positive_variants,
            total_pos - cb_pos,
            label=1,
            language=lang.code,
            desc=f"[{spec.name}] Piper {lang.code} positives",
        )
        synthesize_chatterbox_batch(
            lang,
            lang.positive_variants,
            cb_pos,
            label=1,
            desc=f"[{spec.name}] Chatterbox {lang.code} positives",
        )
        synthesize_piper_batch(
            voices,
            lang.negative_phrases,
            total_neg - cb_neg,
            label=0,
            language=lang.code,
            desc=f"[{spec.name}] Piper {lang.code} negatives",
        )
        synthesize_chatterbox_batch(
            lang,
            lang.negative_phrases,
            cb_neg,
            label=0,
            desc=f"[{spec.name}] Chatterbox {lang.code} negatives",
        )

    return clips


def _augment_into_window(
    clip: SynthesizedClip,
    rirs: list[np.ndarray],
    backgrounds: list[np.ndarray],
    rng: random.Random,
    np_rng: np.random.Generator,
) -> np.ndarray:
    """Embed a speech clip into a 2-second 16 kHz int16 window with real RIR & noise augmentation."""
    audio = clip.audio.copy()

    # Random pitch/tempo micro-stretch via resampling
    rate_factor = rng.uniform(0.88, 1.12)
    new_len = max(int(0.15 * SAMPLE_RATE), int(audio.size * rate_factor))
    if new_len != audio.size:
        audio = signal.resample(audio, new_len).astype(np.float32)

    # Apply real MIT room impulse response (or synthetic echo fallback)
    if rirs and rng.random() < 0.70:
        rir = rng.choice(rirs)
        audio = signal.fftconvolve(audio, rir, mode="full")[
            : audio.size + min(rir.size, 4800)
        ].astype(np.float32)
        peak = float(np.max(np.abs(audio)))
        if peak > 1e-6:
            audio = audio / peak
    elif rng.random() < 0.55:
        delay = rng.randint(int(0.012 * SAMPLE_RATE), int(0.050 * SAMPLE_RATE))
        decay = rng.uniform(0.08, 0.30)
        echoed = np.zeros(audio.size + delay, dtype=np.float32)
        echoed[: audio.size] += audio
        echoed[delay:] += decay * audio
        audio = echoed

    # Subtle mic frequency response coloring (highpass / lowpass)
    if rng.random() < 0.45:
        cutoff = rng.uniform(80.0, 260.0)
        sos = signal.butter(2, cutoff, btype="highpass", fs=SAMPLE_RATE, output="sos")
        audio = signal.sosfilt(sos, audio).astype(np.float32)
    if rng.random() < 0.35:
        cutoff = rng.uniform(4200.0, 7200.0)
        sos = signal.butter(2, cutoff, btype="lowpass", fs=SAMPLE_RATE, output="sos")
        audio = signal.sosfilt(sos, audio).astype(np.float32)

    if audio.size >= CLIP_SAMPLES - 800:
        audio = audio[: CLIP_SAMPLES - 800]

    window = np.zeros(CLIP_SAMPLES, dtype=np.float32)
    if clip.label == 1:
        max_end = CLIP_SAMPLES - rng.randint(400, 3600)
        start = max(0, max_end - audio.size)
    else:
        max_start = max(0, CLIP_SAMPLES - audio.size)
        start = rng.randint(0, max_start) if max_start > 0 else 0

    gain = rng.uniform(0.20, 0.96)
    window[start : start + audio.size] = audio * gain

    # Mix real ESC-50 background noise (with colored noise fallback)
    if rng.random() < 0.85:
        if backgrounds and rng.random() < 0.85:
            bg = rng.choice(backgrounds)
            bg_start = rng.randint(0, bg.size - CLIP_SAMPLES)
            noise_seg = bg[bg_start : bg_start + CLIP_SAMPLES].astype(np.float32)
        else:
            white = np_rng.normal(0.0, 1.0, size=CLIP_SAMPLES).astype(np.float32)
            b, a = signal.butter(1, 0.25)
            noise_seg = signal.lfilter(b, a, white).astype(np.float32)

        noise_rms_cur = max(1e-6, float(np.sqrt(np.mean(noise_seg**2))))
        noise_seg = noise_seg / noise_rms_cur
        speech_rms = max(1e-4, float(np.sqrt(np.mean((audio * gain) ** 2))))
        snr_db = rng.uniform(3.0, 26.0)
        target_noise_rms = speech_rms / (10.0 ** (snr_db / 20.0))
        window += noise_seg * target_noise_rms

    window = np.clip(window, -0.99, 0.99)
    return (window * 32767.0).astype(np.int16)


def _generate_noise_windows(
    count: int,
    backgrounds: list[np.ndarray],
    rng: random.Random,
    np_rng: np.random.Generator,
) -> np.ndarray:
    """Create diverse real environmental noise and synthetic non-speech negative windows."""
    windows = np.zeros((count, CLIP_SAMPLES), dtype=np.int16)
    b, a = signal.butter(1, 0.2)
    for i in range(count):
        if backgrounds and i % 3 != 0:
            bg = rng.choice(backgrounds)
            bg_start = rng.randint(0, bg.size - CLIP_SAMPLES)
            raw = bg[bg_start : bg_start + CLIP_SAMPLES].astype(np.float32)
            peak = float(np.max(np.abs(raw)))
            if peak > 1e-6:
                raw = (raw / peak) * float(rng.uniform(0.05, 0.85))
        else:
            mode = i % 4
            if mode == 0:
                raw = np_rng.normal(0.0, 0.004, size=CLIP_SAMPLES)
            elif mode == 1:
                white = np_rng.normal(0.0, 1.0, size=CLIP_SAMPLES)
                raw = signal.lfilter(b, a, white) * float(np_rng.uniform(0.005, 0.12))
            elif mode == 2:
                t = np.linspace(0.0, CLIP_DURATION_SECONDS, CLIP_SAMPLES, endpoint=False)
                carrier = signal.lfilter(b, a, np_rng.normal(0.0, 1.0, size=CLIP_SAMPLES))
                mod = 0.5 * (1.0 + np.sin(2.0 * np.pi * float(np_rng.uniform(2.0, 7.0)) * t))
                raw = carrier * mod * float(np_rng.uniform(0.02, 0.22))
            else:
                t = np.linspace(0.0, CLIP_DURATION_SECONDS, CLIP_SAMPLES, endpoint=False)
                freq = float(np_rng.uniform(50.0, 180.0))
                raw = np.sin(2.0 * np.pi * freq * t) * float(np_rng.uniform(0.01, 0.10))
                raw += np_rng.normal(0.0, 0.01, size=CLIP_SAMPLES)
        windows[i] = (np.clip(raw, -0.99, 0.99) * 32767.0).astype(np.int16)
    return windows


def _build_feature_dataset(
    base_clips: list[SynthesizedClip],
    augmentation_rounds: int,
    languages: tuple[LanguageTargetConfig, ...],
    rirs: list[np.ndarray],
    backgrounds: list[np.ndarray],
    features_extractor: AudioFeatures,
    seed: int,
    extra_neg_features: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Augment clips, compute embeddings, and optionally append real background speech/music features."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    max_weight = max((lang.weight for lang in languages), default=1.0)
    pos_weight_map = {lang.code: float(lang.weight / max_weight) for lang in languages}

    audio_windows: list[np.ndarray] = []
    labels: list[float] = []
    sample_weights: list[float] = []

    for _ in range(augmentation_rounds):
        for clip in base_clips:
            audio_windows.append(_augment_into_window(clip, rirs, backgrounds, rng, np_rng))
            labels.append(float(clip.label))
            if clip.label == 1:
                sample_weights.append(pos_weight_map.get(clip.language, 1.0))
            else:
                sample_weights.append(1.0)

    noise_count = max(64, len(audio_windows) // 4)
    noise_windows = _generate_noise_windows(noise_count, backgrounds, rng, np_rng)
    for row in noise_windows:
        audio_windows.append(row)
        labels.append(0.0)
        sample_weights.append(1.0)

    stacked = np.stack(audio_windows, axis=0)
    batch_size = min(64, max(2, stacked.shape[0]))
    embeddings = features_extractor.embed_clips(stacked, batch_size=batch_size, ncpu=1).astype(np.float32)

    labels_arr = np.asarray(labels, dtype=np.float32)
    weights_arr = np.asarray(sample_weights, dtype=np.float32)

    if extra_neg_features is not None and extra_neg_features.shape[0] > 0:
        embeddings = np.concatenate((embeddings, extra_neg_features), axis=0)
        extra_zeros = np.zeros(extra_neg_features.shape[0], dtype=np.float32)
        extra_ones = np.ones(extra_neg_features.shape[0], dtype=np.float32)
        labels_arr = np.concatenate((labels_arr, extra_zeros), axis=0)
        weights_arr = np.concatenate((weights_arr, extra_ones), axis=0)

    return embeddings, labels_arr, weights_arr


def _average_models(models: list[WakeWordClassifier]) -> WakeWordClassifier:
    """Average state dicts of top-performing checkpoints."""
    averaged = copy.deepcopy(models[0])
    state = averaged.state_dict()
    for key in state:
        state[key] = state[key].float() * 0.0
    for mdl in models:
        mdl_state = mdl.state_dict()
        for key, val in mdl_state.items():
            state[key] += val.float()
    for key in state:
        state[key] /= float(len(models))
    averaged.load_state_dict(state)
    averaged.eval()
    return averaged


def _evaluate_fp_per_hour(
    model: WakeWordClassifier,
    fp_val_windows: Optional[np.ndarray],
    val_hours: float,
    batch_size: int = 2048,
) -> float:
    """Measure false positives per hour on held-out real speech/music windows."""
    if fp_val_windows is None or fp_val_windows.shape[0] == 0 or val_hours <= 0:
        return 0.0
    model.eval()
    fps = 0
    with torch.no_grad():
        for start in range(0, fp_val_windows.shape[0], batch_size):
            xb = torch.from_numpy(fp_val_windows[start : start + batch_size])
            preds = model(xb).squeeze(1)
            fps += int((preds >= 0.5).sum().item())
    return float(fps) / val_hours


def _train_classifier_multistage(
    X_train: np.ndarray,
    y_train: np.ndarray,
    w_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    fp_val_windows: Optional[np.ndarray],
    fp_val_hours: float,
    spec: ModelTrainingSpec,
) -> WakeWordClassifier:
    """Run multi-stage training with hard-example mining, dynamic negative weighting, and checkpoint averaging."""
    device = torch.device("cpu")
    model = WakeWordClassifier(
        input_shape=(X_train.shape[1], X_train.shape[2]),
        layer_dim=spec.layer_dim,
        n_blocks=spec.n_blocks,
        dropout=spec.dropout,
    ).to(device)
    bce = nn.BCELoss(reduction="none")

    dataset = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(y_train).unsqueeze(1),
        torch.from_numpy(w_train).unsqueeze(1),
    )
    loader = DataLoader(dataset, batch_size=min(spec.batch_size, len(dataset)), shuffle=True, num_workers=0)
    X_val_t = torch.from_numpy(X_val).to(device)

    pos_count = max(1, int((y_train == 1.0).sum()))
    neg_count = max(1, int((y_train == 0.0).sum()))
    pos_balance_boost = max(1.0, (neg_count / pos_count) * 0.35)

    stage_epochs = (
        spec.epochs,
        max(1, spec.epochs // 2),
        max(1, (spec.epochs * 2) // 5),
    )
    stage_lrs = (spec.lr, spec.lr / 3.0, spec.lr / 10.0)

    checkpoints: list[tuple[WakeWordClassifier, float, float, float]] = []
    cur_neg_weight_max = spec.max_negative_weight

    for stage_idx, (epochs, lr) in enumerate(zip(stage_epochs, stage_lrs), start=1):
        if epochs <= 0:
            continue
        print(
            f"\n[{spec.name}] Stage {stage_idx}/3 (epochs={epochs}, lr={lr:.1e}, max_neg_weight={cur_neg_weight_max:.1f})",
            flush=True,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
        neg_schedule = np.linspace(1.0, cur_neg_weight_max, epochs)

        best_stage_fp_hr = float("inf")
        for epoch in range(1, epochs + 1):
            model.train()
            neg_mult = float(neg_schedule[epoch - 1])
            total_loss = 0.0
            total_items = 0

            for xb, yb, wb in loader:
                optimizer.zero_grad()
                preds = model(xb)

                y_flat = yb.squeeze(1)
                p_flat = preds.squeeze(1)
                keep = ((y_flat == 0.0) & (p_flat >= 0.001)) | ((y_flat == 1.0) & (p_flat < 0.999))
                if not torch.any(keep):
                    continue

                preds_k = preds[keep]
                yb_k = yb[keep]
                wb_k = wb[keep].clone()
                wb_k[yb_k == 1.0] *= pos_balance_boost
                wb_k[yb_k == 0.0] *= neg_mult

                loss = (bce(preds_k, yb_k) * wb_k).mean()
                loss.backward()
                optimizer.step()

                count_k = int(keep.sum().item())
                total_loss += float(loss.item()) * count_k
                total_items += count_k

            scheduler.step()

            if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
                model.eval()
                with torch.no_grad():
                    val_preds = model(X_val_t).squeeze(1).numpy()

                pos_mask = y_val == 1.0
                val_recall = float((val_preds[pos_mask] >= 0.5).mean()) if np.any(pos_mask) else 0.0
                val_acc = float(((val_preds >= 0.5) == (y_val == 1.0)).mean())
                fp_hr = _evaluate_fp_per_hour(model, fp_val_windows, fp_val_hours)
                best_stage_fp_hr = min(best_stage_fp_hr, fp_hr)

                checkpoints.append((copy.deepcopy(model), val_acc, val_recall, fp_hr))
                avg_loss = total_loss / max(1, total_items)
                print(
                    f"Stage {stage_idx} Epoch {epoch:3d}/{epochs} | loss={avg_loss:.4f} | "
                    f"val_acc={val_acc:.3f} | val_recall={val_recall:.3f} | val_fp_hr={fp_hr:.2f}",
                    flush=True,
                )

        if best_stage_fp_hr > spec.target_fp_per_hour:
            cur_neg_weight_max *= 2.0

    accs = np.array([c[1] for c in checkpoints], dtype=np.float32)
    recalls = np.array([c[2] for c in checkpoints], dtype=np.float32)
    fp_hrs = np.array([c[3] for c in checkpoints], dtype=np.float32)

    viable_mask = recalls >= min(0.5, float(np.max(recalls)))
    if np.any(viable_mask):
        acc_thr = float(np.percentile(accs[viable_mask], 75))
        rec_thr = float(np.percentile(recalls[viable_mask], 75))
        fp_thr = float(np.percentile(fp_hrs[viable_mask], 25))
        selected = [
            mdl
            for (mdl, acc, rec, fp_hr), is_viable in zip(checkpoints, viable_mask)
            if is_viable and acc >= acc_thr and rec >= rec_thr and fp_hr <= fp_thr
        ]
    else:
        selected = []

    if not selected:
        best_idx = int(np.argmax(recalls - 0.05 * fp_hrs))
        selected = [checkpoints[best_idx][0]]

    print(f"[{spec.name}] Averaging {len(selected)} top checkpoint(s) out of {len(checkpoints)}.", flush=True)
    return _average_models(selected)


def _export_onnx(model: WakeWordClassifier, output_path: Path) -> None:
    """Export trained classifier to a single self-contained ONNX file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.eval().cpu()
    dummy_input = torch.randn(1, model_cpu.input_shape[0], model_cpu.input_shape[1], dtype=torch.float32)

    export_params = inspect.signature(torch.onnx.export).parameters
    export_kwargs: dict[str, object] = {
        "input_names": ["input"],
        "output_names": [output_path.stem],
        "opset_version": 18 if "dynamo" in export_params else 17,
    }
    if "dynamo" in export_params:
        export_kwargs["dynamo"] = True
    if "external_data" in export_params:
        export_kwargs["external_data"] = False

    torch.onnx.export(model_cpu, (dummy_input,), str(output_path), **export_kwargs)
    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)


def _evaluate_exported_onnx(
    spec: ModelTrainingSpec,
    melspec_path: Path,
    embedding_path: Path,
    val_clips: list[SynthesizedClip],
    rirs: list[np.ndarray],
    backgrounds: list[np.ndarray],
) -> None:
    """Verify the exported ONNX model through openWakeWord's streaming inference pipeline."""
    oww = OwwInferenceModel(
        wakeword_models=[str(spec.output)],
        melspec_model_path=str(melspec_path),
        embedding_model_path=str(embedding_path),
        inference_framework="onnx",
    )
    model_key = next(iter(oww.models.keys()))
    rng = random.Random(spec.seed + 999)
    np_rng = np.random.default_rng(spec.seed + 999)

    lang_codes = [lang.code for lang in spec.languages]
    results: dict[tuple[int, str], list[float]] = {
        (label, code): [] for label in (1, 0) for code in lang_codes
    }

    for clip in val_clips:
        if (clip.label, clip.language) not in results:
            continue
        window = _augment_into_window(clip, rirs, backgrounds, rng, np_rng)
        oww.reset()
        scores = oww.predict_clip(window, padding=0, chunk_size=1280)
        peak_score = max((float(frame.get(model_key, 0.0)) for frame in scores), default=0.0)
        results[(clip.label, clip.language)].append(peak_score)

    def summarize(scores: list[float]) -> str:
        if not scores:
            return "n/a"
        arr = np.asarray(scores, dtype=np.float32)
        return f"{float((arr >= 0.5).mean()):.3f} (mean_score={float(arr.mean()):.3f}, n={len(scores)})"

    print(f"\nExported model verification ({spec.output}):", flush=True)
    for code in lang_codes:
        print(f"  [{code}] positive recall (@0.5): {summarize(results[(1, code)])}", flush=True)
        print(f"  [{code}] negative FP (@0.5):     {summarize(results[(0, code)])}", flush=True)


def _train_single_model(
    spec: ModelTrainingSpec,
    shared_cache: dict[tuple[Path, bool], dict[str, Any]],
    voice_cache: dict[Path, PiperVoice],
    chatterbox_cache: dict[tuple[Path, str, str], ChatterboxEngine],
) -> None:
    """Train and export one model according to its resolved ModelTrainingSpec."""
    random.seed(spec.seed)
    np.random.seed(spec.seed)
    torch.manual_seed(spec.seed)

    lang_summary = ", ".join(f"{lang.code}={lang.weight:.2f}" for lang in spec.languages)
    print(
        f"\n=== Training '{spec.name}' (phrase='{spec.phrase}', languages=[{lang_summary}], "
        f"positives={spec.positive_samples}x{spec.augmentation_rounds}, "
        f"negatives={spec.negative_samples}x{spec.augmentation_rounds}) ===",
        flush=True,
    )

    melspec_path, embedding_path = _ensure_shared_oww_models(spec.models_dir)
    voices_by_lang: dict[str, list[PiperVoice]] = {}
    chatterbox_by_lang: dict[str, tuple[ChatterboxEngine, str, str, list[Optional[Path]]]] = {}
    for lang in spec.languages:
        piper_paths, explicit_cb = _split_language_voices(lang.voices)
        voices_by_lang[lang.code] = _load_piper_voices(
            piper_paths, spec.voices_dir, lang.code, voice_cache
        )
        cb_target = _resolve_chatterbox_target(
            lang=lang,
            explicit_specs=explicit_cb,
            chatterbox_cache_dir=spec.chatterbox_cache_dir,
            has_piper=bool(piper_paths),
        )
        if cb_target is not None:
            t3_model, cb_lang = cb_target
            cb_key = (spec.chatterbox_cache_dir, spec.chatterbox_device, t3_model)
            cb_engine = chatterbox_cache.get(cb_key)
            if cb_engine is None:
                cb_engine = ChatterboxEngine(
                    cache_dir=spec.chatterbox_cache_dir,
                    device=spec.chatterbox_device,
                    t3_model=t3_model,
                )
                chatterbox_cache[cb_key] = cb_engine
            prompts = _build_chatterbox_prompt_pool(
                cb_lang=cb_lang,
                female_weight=lang.chatterbox_female_weight,
                prompt_specs=lang.chatterbox_audio_prompts,
                chatterbox_cache_dir=spec.chatterbox_cache_dir,
                voices_dir=spec.voices_dir,
                voice_cache=voice_cache,
            )
            chatterbox_by_lang[lang.code] = (cb_engine, t3_model, cb_lang, prompts)
            print(
                f"Enabled Chatterbox ({t3_model}, lang='{cb_lang}', ratio={lang.chatterbox_ratio:.2f}, "
                f"max_samples={lang.chatterbox_max_samples}, female_weight={lang.chatterbox_female_weight:.2f}, "
                f"prompts={len(prompts)}) for '{lang.code}'",
                flush=True,
            )

    cache_key = (spec.training_dir, spec.skip_external_datasets)
    if cache_key not in shared_cache:
        shared_cache[cache_key] = {
            "rirs": _load_mit_rirs(spec.training_dir, spec.skip_external_datasets),
            "backgrounds": _load_esc50_backgrounds(spec.training_dir, spec.skip_external_datasets),
            "fp_features": _load_real_fp_features(spec.training_dir, spec.skip_external_datasets),
        }

    rirs = shared_cache[cache_key]["rirs"]
    backgrounds = shared_cache[cache_key]["backgrounds"]
    real_neg_train, real_fp_val = shared_cache[cache_key]["fp_features"]

    rng = random.Random(spec.seed)
    base_clips = _generate_base_tts_clips(spec, voices_by_lang, chatterbox_by_lang, rng)

    rng.shuffle(base_clips)
    val_split = max(20, len(base_clips) // 5)
    val_clips = base_clips[:val_split]
    train_clips = base_clips[val_split:]

    features_extractor = AudioFeatures(
        melspec_model_path=str(melspec_path),
        embedding_model_path=str(embedding_path),
        inference_framework="onnx",
    )

    print(f"[{spec.name}] Augmenting and extracting openWakeWord training embeddings...", flush=True)
    X_train, y_train, w_train = _build_feature_dataset(
        base_clips=train_clips,
        augmentation_rounds=spec.augmentation_rounds,
        languages=spec.languages,
        rirs=rirs,
        backgrounds=backgrounds,
        features_extractor=features_extractor,
        seed=spec.seed,
        extra_neg_features=real_neg_train,
    )

    print(f"[{spec.name}] Augmenting and extracting openWakeWord validation embeddings...", flush=True)
    X_val, y_val, _ = _build_feature_dataset(
        base_clips=val_clips,
        augmentation_rounds=max(1, spec.augmentation_rounds // 3),
        languages=spec.languages,
        rirs=rirs,
        backgrounds=backgrounds,
        features_extractor=features_extractor,
        seed=spec.seed + 1,
    )

    fp_val_hours = OWW_VAL_TOTAL_HOURS * 0.30 if real_fp_val is not None else 0.0
    print(
        f"[{spec.name}] Training classifier on {X_train.shape[0]} train / {X_val.shape[0]} val examples...",
        flush=True,
    )
    model = _train_classifier_multistage(
        X_train=X_train,
        y_train=y_train,
        w_train=w_train,
        X_val=X_val,
        y_val=y_val,
        fp_val_windows=real_fp_val,
        fp_val_hours=fp_val_hours,
        spec=spec,
    )

    _export_onnx(model, spec.output)
    _evaluate_exported_onnx(
        spec=spec,
        melspec_path=melspec_path,
        embedding_path=embedding_path,
        val_clips=val_clips,
        rirs=rirs,
        backgrounds=backgrounds,
    )
    print(f"\nSaved custom wake-word model to {spec.output}", flush=True)


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train custom openWakeWord ONNX wake-word models using global and "
            "language/region-specific settings from a configuration file."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=f"Path to JSON/YAML training configuration file (default: {DEFAULT_CONFIG_PATH})",
    )
    parser.add_argument(
        "-m",
        "--model",
        dest="models",
        action="append",
        default=None,
        help="Train only the named model entry from the config (repeatable).",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List all models defined in the config file and exit.",
    )
    parser.add_argument(
        "--update-languages",
        action="store_true",
        help="Update the config file's 'languages' catalog from rhasspy/piper-voices and exit.",
    )
    parser.add_argument("--phrase", type=str, default=None, help="Override wake-word phrase")
    parser.add_argument("--max-voices", type=int, default=None, help="Override max Piper voices loaded per language")
    parser.add_argument("--output", type=Path, default=None, help="Override output ONNX path (single model only)")
    parser.add_argument("--models-dir", type=Path, default=None, help="Override shared openWakeWord models directory")
    parser.add_argument("--voices-dir", type=Path, default=None, help="Override Piper voices cache directory")
    parser.add_argument("--training-dir", type=Path, default=None, help="Override training datasets cache directory")
    parser.add_argument("--positive-samples", type=int, default=None, help="Override base positive sample count")
    parser.add_argument("--negative-samples", type=int, default=None, help="Override base negative sample count")
    parser.add_argument("--augmentation-rounds", type=int, default=None, help="Override augmentation rounds per clip")
    parser.add_argument("--layer-dim", type=int, default=None, help="Override DNN hidden layer dimension")
    parser.add_argument("--n-blocks", type=int, default=None, help="Override number of FCN blocks")
    parser.add_argument("--epochs", type=int, default=None, help="Override Stage 1 epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override training batch size")
    parser.add_argument("--lr", type=float, default=None, help="Override Stage 1 peak learning rate")
    parser.add_argument("--max-negative-weight", type=float, default=None, help="Override max negative loss multiplier")
    parser.add_argument("--target-fp-per-hour", type=float, default=None, help="Override target FP/hr threshold")
    parser.add_argument(
        "--skip-external-datasets",
        action="store_true",
        default=None,
        help="Skip downloading MIT RIR, ESC-50 noise, and validation_set_features.npy",
    )
    parser.add_argument(
        "--chatterbox",
        dest="chatterbox_mode",
        choices=("auto", "on", "off"),
        default=None,
        help="Chatterbox Multilingual TTS integration mode: auto (when installed & cached), on, or off",
    )
    parser.add_argument(
        "--chatterbox-ratio",
        type=float,
        default=None,
        help="Fraction [0.0-1.0] of base clips per supported language synthesized via Chatterbox",
    )
    parser.add_argument(
        "--chatterbox-max-samples",
        type=int,
        default=None,
        help="Max Chatterbox base clips (pos + neg) per language when combined with Piper (0 = uncapped)",
    )
    parser.add_argument(
        "--chatterbox-cache-dir",
        type=Path,
        default=None,
        help="Override Chatterbox Multilingual V3 HuggingFace model cache directory",
    )
    parser.add_argument(
        "--chatterbox-device",
        type=str,
        default=None,
        help="Torch device for Chatterbox synthesis (auto, cpu, mps, cuda)",
    )
    parser.add_argument(
        "--chatterbox-audio-prompt",
        dest="chatterbox_audio_prompts",
        action="append",
        default=None,
        help="WAV file or directory of reference voice clips for Chatterbox cloning (repeatable)",
    )
    parser.add_argument(
        "--chatterbox-female-weight",
        type=float,
        default=None,
        help="Fraction [0.0-1.0] of Chatterbox prompts sourced from female voices (default: 0.75)",
    )
    parser.add_argument("--seed", type=int, default=None, help="Override random seed")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)

    cli_overrides: dict[str, Any] = {
        "phrase": args.phrase,
        "max_voices": args.max_voices,
        "output": args.output,
        "models_dir": args.models_dir,
        "voices_dir": args.voices_dir,
        "training_dir": args.training_dir,
        "positive_samples": args.positive_samples,
        "negative_samples": args.negative_samples,
        "augmentation_rounds": args.augmentation_rounds,
        "layer_dim": args.layer_dim,
        "n_blocks": args.n_blocks,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "max_negative_weight": args.max_negative_weight,
        "target_fp_per_hour": args.target_fp_per_hour,
        "skip_external_datasets": args.skip_external_datasets,
        "chatterbox_mode": args.chatterbox_mode,
        "chatterbox_ratio": args.chatterbox_ratio,
        "chatterbox_max_samples": args.chatterbox_max_samples,
        "chatterbox_cache_dir": args.chatterbox_cache_dir,
        "chatterbox_device": args.chatterbox_device,
        "chatterbox_audio_prompts": args.chatterbox_audio_prompts,
        "chatterbox_female_weight": args.chatterbox_female_weight,
        "seed": args.seed,
    }

    try:
        config_path = _resolve_repo_path(args.config)

        if args.update_languages:
            num_langs, num_voices = update_languages_config(config_path)
            print(
                f"Updated {num_langs} language/region entries ({num_voices} unique speaker voices) in {config_path}",
                flush=True,
            )
            return 0

        config_data = _load_config_file(config_path)

        if args.list_models:
            all_specs = _build_training_specs(config_data, cli_overrides, include_disabled=True)
            print(f"Configured models in {config_path}:")
            for spec in all_specs:
                langs = ", ".join(f"{l.code}:{l.weight:.2f}" for l in spec.languages)
                status = "enabled" if spec.enabled else "disabled"
                print(f"  - {spec.name} ({status}) | phrase='{spec.phrase}' | languages=[{langs}] -> {spec.output}")
            return 0

        specs = _build_training_specs(
            config_data=config_data,
            cli_overrides=cli_overrides,
            selected_model_names=args.models,
        )
    except (FileNotFoundError, ValueError, json.JSONDecodeError, yaml.YAMLError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    shared_cache: dict[tuple[Path, bool], dict[str, Any]] = {}
    voice_cache: dict[Path, PiperVoice] = {}
    chatterbox_cache: dict[tuple[Path, str, str], ChatterboxEngine] = {}
    try:
        for spec in specs:
            _train_single_model(spec, shared_cache, voice_cache, chatterbox_cache)
    finally:
        for cb_engine in chatterbox_cache.values():
            cb_engine.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
