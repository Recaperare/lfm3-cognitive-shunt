from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple


@dataclass(frozen=True)
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 8082
    save_debug_wavs: bool = False
    debug_dir: str = "debug_audio"


@dataclass(frozen=True)
class Lfm3Config:
    model_path: str = r"C:\Users\Erik\Models\LFM3-Omni-2B-Uncensored"
    device: str = "cuda"
    dtype: str = "float16"
    audio_seed: int = 42
    asr_max_new_tokens: int = 384
    vision_max_new_tokens: int = 160
    tts_max_new_tokens: int = 1536
    audio_temperature: float = 0.32
    audio_repetition_penalty: float = 1.35
    fused_rms_norm: bool = True
    compile_depth_decoder: bool = True
    warmup_on_load: bool = True


@dataclass(frozen=True)
class ReasoningModeConfig:
    max_tokens: int
    enable_thinking: bool
    system_prompt: str
    reasoning_budget: int = -1
    max_thought_chars: int = -1


@dataclass(frozen=True)
class ReasonerConfig:
    base_url: str = "http://127.0.0.1:8083"
    model_name: str = "qwen-9b-tools"
    default_mode: str = "brief"
    temperature: float = 0.8
    presence_penalty: float = 0.35
    timeout_seconds: float = 90.0
    max_history_tokens: int = 2200
    min_clause_chars: int = 12
    first_clause_split_chars: int = 24
    clause_split_chars: int = 65
    social_bypass_enabled: bool = True
    social_bypass_max_words: int = 10
    length_creep_guard: bool = True
    length_creep_window: int = 2
    length_creep_trigger_chars: int = 650
    length_creep_modes: Tuple[str, ...] = ("direct", "brief")
    modes: Dict[str, ReasoningModeConfig] = field(default_factory=dict)

    @property
    def completions_url(self) -> str:
        return f"{self.base_url.rstrip('/')}/v1/chat/completions"

    @property
    def health_url(self) -> str:
        return f"{self.base_url.rstrip('/')}/health"


@dataclass(frozen=True)
class AudioConfig:
    client_sample_rate: int = 24000
    asr_sample_rate: int = 16000
    min_pcm_bytes: int = 3200
    norm_noise_floor: float = 0.035
    norm_max_gain: float = 6.0
    norm_target_peak: float = 0.90


@dataclass(frozen=True)
class AppConfig:
    base_dir: Path
    server: ServerConfig
    lfm3: Lfm3Config
    reasoner: ReasonerConfig
    audio: AudioConfig
    voice_system_prompt: str

    @property
    def index_file(self) -> Path:
        return self.base_dir / "index.html"

    @property
    def debug_path(self) -> Path:
        p = Path(self.server.debug_dir)
        return p if p.is_absolute() else (self.base_dir / p)


def load_config(config_path: str | Path | None = None) -> AppConfig:
    base_dir = Path(__file__).resolve().parent
    path = Path(config_path) if config_path else (base_dir / "config.toml")

    raw = {}
    if path.exists():
        with open(path, "rb") as f:
            raw = tomllib.load(f)

    srv_raw = raw.get("server", {})
    lfm_raw = raw.get("lfm3", {})
    rsn_raw = raw.get("reasoner", {})
    aud_raw = raw.get("audio", {})
    prm_raw = raw.get("prompts", {})

    modes: Dict[str, ReasoningModeConfig] = {}
    for name, m_cfg in rsn_raw.get("modes", {}).items():
        modes[name] = ReasoningModeConfig(
            max_tokens=int(m_cfg.get("max_tokens", 1536)),
            enable_thinking=bool(m_cfg.get("enable_thinking", True)),
            system_prompt=str(m_cfg.get("system_prompt", "")).strip(),
            reasoning_budget=int(m_cfg.get("reasoning_budget", -1)),
            max_thought_chars=int(m_cfg.get("max_thought_chars", -1)),
        )

    if not modes:
        modes["brief"] = ReasoningModeConfig(
            max_tokens=1536,
            enable_thinking=True,
            system_prompt="You are a natural spoken voice collaborator.",
            reasoning_budget=140,
            max_thought_chars=520,
        )

    raw_creep_modes = rsn_raw.get("length_creep_modes", ReasonerConfig.length_creep_modes)
    if isinstance(raw_creep_modes, str):
        length_creep_modes = tuple(m.strip() for m in raw_creep_modes.split(",") if m.strip())
    else:
        length_creep_modes = tuple(str(m).strip() for m in raw_creep_modes if str(m).strip())

    model_path = os.environ.get("LFM3_MODEL_PATH", lfm_raw.get("model_path", Lfm3Config.model_path))
    reasoner_url = os.environ.get("REASONER_BASE_URL", rsn_raw.get("base_url", ReasonerConfig.base_url))

    return AppConfig(
        base_dir=base_dir,
        server=ServerConfig(
            host=str(srv_raw.get("host", ServerConfig.host)),
            port=int(srv_raw.get("port", ServerConfig.port)),
            save_debug_wavs=bool(srv_raw.get("save_debug_wavs", ServerConfig.save_debug_wavs)),
            debug_dir=str(srv_raw.get("debug_dir", ServerConfig.debug_dir)),
        ),
        lfm3=Lfm3Config(
            model_path=str(model_path),
            device=str(lfm_raw.get("device", Lfm3Config.device)),
            dtype=str(lfm_raw.get("dtype", Lfm3Config.dtype)),
            audio_seed=int(lfm_raw.get("audio_seed", Lfm3Config.audio_seed)),
            asr_max_new_tokens=int(lfm_raw.get("asr_max_new_tokens", Lfm3Config.asr_max_new_tokens)),
            vision_max_new_tokens=int(lfm_raw.get("vision_max_new_tokens", Lfm3Config.vision_max_new_tokens)),
            tts_max_new_tokens=int(lfm_raw.get("tts_max_new_tokens", Lfm3Config.tts_max_new_tokens)),
            audio_temperature=float(lfm_raw.get("audio_temperature", Lfm3Config.audio_temperature)),
            audio_repetition_penalty=float(lfm_raw.get("audio_repetition_penalty", Lfm3Config.audio_repetition_penalty)),
            fused_rms_norm=bool(lfm_raw.get("fused_rms_norm", Lfm3Config.fused_rms_norm)),
            compile_depth_decoder=bool(lfm_raw.get("compile_depth_decoder", Lfm3Config.compile_depth_decoder)),
            warmup_on_load=bool(lfm_raw.get("warmup_on_load", Lfm3Config.warmup_on_load)),
        ),
        reasoner=ReasonerConfig(
            base_url=str(reasoner_url),
            model_name=str(rsn_raw.get("model_name", ReasonerConfig.model_name)),
            default_mode=str(rsn_raw.get("default_mode", ReasonerConfig.default_mode)),
            temperature=float(rsn_raw.get("temperature", ReasonerConfig.temperature)),
            presence_penalty=float(rsn_raw.get("presence_penalty", ReasonerConfig.presence_penalty)),
            timeout_seconds=float(rsn_raw.get("timeout_seconds", ReasonerConfig.timeout_seconds)),
            max_history_tokens=int(rsn_raw.get("max_history_tokens", ReasonerConfig.max_history_tokens)),
            min_clause_chars=int(rsn_raw.get("min_clause_chars", ReasonerConfig.min_clause_chars)),
            first_clause_split_chars=int(rsn_raw.get("first_clause_split_chars", ReasonerConfig.first_clause_split_chars)),
            clause_split_chars=int(rsn_raw.get("clause_split_chars", ReasonerConfig.clause_split_chars)),
            social_bypass_enabled=bool(rsn_raw.get("social_bypass_enabled", ReasonerConfig.social_bypass_enabled)),
            social_bypass_max_words=int(rsn_raw.get("social_bypass_max_words", ReasonerConfig.social_bypass_max_words)),
            length_creep_guard=bool(rsn_raw.get("length_creep_guard", ReasonerConfig.length_creep_guard)),
            length_creep_window=int(rsn_raw.get("length_creep_window", ReasonerConfig.length_creep_window)),
            length_creep_trigger_chars=int(
                rsn_raw.get("length_creep_trigger_chars", ReasonerConfig.length_creep_trigger_chars)
            ),
            length_creep_modes=length_creep_modes,
            modes=modes,
        ),
        audio=AudioConfig(
            client_sample_rate=int(aud_raw.get("client_sample_rate", AudioConfig.client_sample_rate)),
            asr_sample_rate=int(aud_raw.get("asr_sample_rate", AudioConfig.asr_sample_rate)),
            min_pcm_bytes=int(aud_raw.get("min_pcm_bytes", AudioConfig.min_pcm_bytes)),
            norm_noise_floor=float(aud_raw.get("norm_noise_floor", AudioConfig.norm_noise_floor)),
            norm_max_gain=float(aud_raw.get("norm_max_gain", AudioConfig.norm_max_gain)),
            norm_target_peak=float(aud_raw.get("norm_target_peak", AudioConfig.norm_target_peak)),
        ),
        voice_system_prompt=str(prm_raw.get("voice_system", "")).strip(),
    )