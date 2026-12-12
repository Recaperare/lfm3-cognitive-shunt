from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple


@dataclass(frozen=True)
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 8082
    save_debug_wavs: bool = False
    debug_dir: str = "debug_audio"


@dataclass(frozen=True)
class Lfm3Config:
    model_path: str = r"C:\AI\models\LFM3-Omni-2B-Uncensored"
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
    system_prompt: str = ""
    spoken_cadence: str = ""
    reasoning_budget: int = -1
    max_thought_chars: int = -1


@dataclass(frozen=True)
class RoleLensConfig:
    name: str
    label: str
    description: str = ""
    prompt: str = ""
    temperature: Optional[float] = None
    allow_long_form: bool = False


@dataclass(frozen=True)
class ReasonerConfig:
    base_url: str = "http://127.0.0.1:8083"
    model_name: str = "gemma4-12b-qat-mtp"
    default_mode: str = "brief"
    default_lens: str = "observer"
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
    supports_thinking: bool = True
    tools_enabled: bool = True
    max_tool_rounds: int = 3
    base_epistemic_prompt: str = ""
    desk_cadence: str = ""
    modes: Dict[str, ReasoningModeConfig] = field(default_factory=dict)
    lenses: Dict[str, RoleLensConfig] = field(default_factory=dict)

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
class BiometricsConfig:
    enabled: bool = True
    db_path: str = r"V:\biometrics\biometrics.db"
    min_voiced_s: float = 1.5
    min_snr_db: float = 10.0
    default_recent_hours: float = 24.0
    default_baseline_days: int = 30
    min_baseline_samples: int = 5


@dataclass(frozen=True)
class MemoryConfig:
    enabled: bool = True
    db_path: str = r"V:\memory\memory.db"
    profile_max_chars: int = 1400
    allow_tool_writes: bool = True
    distill_max_turns: int = 20
    distill_temperature: float = 0.2
    distill_max_tokens: int = 1024


@dataclass(frozen=True)
class VaultConfig:
    enabled: bool = True
    docs_root: str = r"V:\Vault_Docs"
    db_path: str = r"V:\vault\vault.db"
    chunk_chars: int = 1400
    chunk_overlap: int = 200
    default_search_limit: int = 6
    max_chunk_window: int = 2
    ocr_min_chars_per_page: int = 60
    ocr_min_readable_ratio: float = 0.25
    ocr_tessdata_dir: str = r"C:\AI\tessdata"
    ocr_default_lang: str = "eng"
    ocr_multilang_lang: str = "eng+ara"
    ocr_multilang_collections: Tuple[str, ...] = ("religion",)
    ocr_dpi: int = 240
    vision_archival_max_tokens: int = 320
    vision_archival_max_dim: int = 896
    enrich_auto_start: bool = False
    semantic_enabled: bool = True
    embed_model_path: str = r"C:\AI\Models\multilingual-e5-base"
    embed_model_id: str = "intfloat/multilingual-e5-base"
    embed_dtype: str = "bfloat16"
    embed_batch_size: int = 16
    hybrid_rrf_k: int = 60
    semantic_candidate_k: int = 30


@dataclass(frozen=True)
class AppConfig:
    base_dir: Path
    server: ServerConfig
    lfm3: Lfm3Config
    reasoner: ReasonerConfig
    audio: AudioConfig
    biometrics: BiometricsConfig
    memory: MemoryConfig
    vault: VaultConfig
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
    bio_raw = raw.get("biometrics", {})
    mem_raw = raw.get("memory", {})
    vlt_raw = raw.get("vault", {})
    prm_raw = raw.get("prompts", {})

    modes: Dict[str, ReasoningModeConfig] = {}
    for name, m_cfg in rsn_raw.get("modes", {}).items():
        modes[name] = ReasoningModeConfig(
            max_tokens=int(m_cfg.get("max_tokens", 1536)),
            enable_thinking=bool(m_cfg.get("enable_thinking", True)),
            system_prompt=str(m_cfg.get("system_prompt", "")).strip(),
            spoken_cadence=str(m_cfg.get("spoken_cadence", "")).strip(),
            reasoning_budget=int(m_cfg.get("reasoning_budget", -1)),
            max_thought_chars=int(m_cfg.get("max_thought_chars", -1)),
        )

    if not modes:
        modes["brief"] = ReasoningModeConfig(
            max_tokens=1536,
            enable_thinking=True,
            system_prompt="You are a natural spoken voice collaborator.",
            spoken_cadence="",
            reasoning_budget=140,
            max_thought_chars=520,
        )

    lenses: Dict[str, RoleLensConfig] = {}
    for name, l_cfg in rsn_raw.get("lenses", {}).items():
        raw_temp = l_cfg.get("temperature", None)
        lenses[name] = RoleLensConfig(
            name=str(name),
            label=str(l_cfg.get("label", str(name).title())).strip(),
            description=str(l_cfg.get("description", "")).strip(),
            prompt=str(l_cfg.get("prompt", "")).strip(),
            temperature=float(raw_temp) if raw_temp is not None else None,
            allow_long_form=bool(l_cfg.get("allow_long_form", False)),
        )

    if not lenses:
        lenses["observer"] = RoleLensConfig(
            name="observer",
            label="Observer",
            description="Grounded conversational partner and outside observer.",
            prompt="",
            temperature=None,
            allow_long_form=False,
        )

    default_lens = str(rsn_raw.get("default_lens", ReasonerConfig.default_lens)).strip()
    if default_lens not in lenses:
        default_lens = next(iter(lenses))

    raw_creep_modes = rsn_raw.get("length_creep_modes", ReasonerConfig.length_creep_modes)
    if isinstance(raw_creep_modes, str):
        length_creep_modes = tuple(m.strip() for m in raw_creep_modes.split(",") if m.strip())
    else:
        length_creep_modes = tuple(str(m).strip() for m in raw_creep_modes if str(m).strip())

    raw_multi_cols = vlt_raw.get("ocr_multilang_collections", VaultConfig.ocr_multilang_collections)
    if isinstance(raw_multi_cols, str):
        ocr_multilang_collections = tuple(c.strip().lower() for c in raw_multi_cols.split(",") if c.strip())
    else:
        ocr_multilang_collections = tuple(str(c).strip().lower() for c in raw_multi_cols if str(c).strip())

    model_path = os.environ.get("LFM3_MODEL_PATH", lfm_raw.get("model_path", Lfm3Config.model_path))
    reasoner_url = os.environ.get("REASONER_BASE_URL", rsn_raw.get("base_url", ReasonerConfig.base_url))
    bio_db_path = os.environ.get("BIOMETRICS_DB_PATH", bio_raw.get("db_path", BiometricsConfig.db_path))
    mem_db_path = os.environ.get("MEMORY_DB_PATH", mem_raw.get("db_path", MemoryConfig.db_path))
    vault_docs_root = os.environ.get("VAULT_DOCS_ROOT", vlt_raw.get("docs_root", VaultConfig.docs_root))
    vault_db_path = os.environ.get("VAULT_DB_PATH", vlt_raw.get("db_path", VaultConfig.db_path))
    ocr_tessdata_dir = os.environ.get("TESSDATA_PREFIX", vlt_raw.get("ocr_tessdata_dir", VaultConfig.ocr_tessdata_dir))
    embed_model_path = os.environ.get(
        "VAULT_EMBED_MODEL_PATH", vlt_raw.get("embed_model_path", VaultConfig.embed_model_path)
    )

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
            default_lens=default_lens,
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
            supports_thinking=bool(rsn_raw.get("supports_thinking", ReasonerConfig.supports_thinking)),
            tools_enabled=bool(rsn_raw.get("tools_enabled", ReasonerConfig.tools_enabled)),
            max_tool_rounds=max(1, int(rsn_raw.get("max_tool_rounds", ReasonerConfig.max_tool_rounds))),
            base_epistemic_prompt=str(rsn_raw.get("base_epistemic_prompt", "")).strip(),
            desk_cadence=str(rsn_raw.get("desk_cadence", "")).strip(),
            modes=modes,
            lenses=lenses,
        ),
        audio=AudioConfig(
            client_sample_rate=int(aud_raw.get("client_sample_rate", AudioConfig.client_sample_rate)),
            asr_sample_rate=int(aud_raw.get("asr_sample_rate", AudioConfig.asr_sample_rate)),
            min_pcm_bytes=int(aud_raw.get("min_pcm_bytes", AudioConfig.min_pcm_bytes)),
            norm_noise_floor=float(aud_raw.get("norm_noise_floor", AudioConfig.norm_noise_floor)),
            norm_max_gain=float(aud_raw.get("norm_max_gain", AudioConfig.norm_max_gain)),
            norm_target_peak=float(aud_raw.get("norm_target_peak", AudioConfig.norm_target_peak)),
        ),
        biometrics=BiometricsConfig(
            enabled=bool(bio_raw.get("enabled", BiometricsConfig.enabled)),
            db_path=str(bio_db_path),
            min_voiced_s=max(0.25, float(bio_raw.get("min_voiced_s", BiometricsConfig.min_voiced_s))),
            min_snr_db=float(bio_raw.get("min_snr_db", BiometricsConfig.min_snr_db)),
            default_recent_hours=max(
                0.5, float(bio_raw.get("default_recent_hours", BiometricsConfig.default_recent_hours))
            ),
            default_baseline_days=max(
                1, int(bio_raw.get("default_baseline_days", BiometricsConfig.default_baseline_days))
            ),
            min_baseline_samples=max(
                3, int(bio_raw.get("min_baseline_samples", BiometricsConfig.min_baseline_samples))
            ),
        ),
        memory=MemoryConfig(
            enabled=bool(mem_raw.get("enabled", MemoryConfig.enabled)),
            db_path=str(mem_db_path),
            profile_max_chars=max(200, int(mem_raw.get("profile_max_chars", MemoryConfig.profile_max_chars))),
            allow_tool_writes=bool(mem_raw.get("allow_tool_writes", MemoryConfig.allow_tool_writes)),
            distill_max_turns=max(1, int(mem_raw.get("distill_max_turns", MemoryConfig.distill_max_turns))),
            distill_temperature=max(
                0.0, min(1.5, float(mem_raw.get("distill_temperature", MemoryConfig.distill_temperature)))
            ),
            distill_max_tokens=max(128, int(mem_raw.get("distill_max_tokens", MemoryConfig.distill_max_tokens))),
        ),
        vault=VaultConfig(
            enabled=bool(vlt_raw.get("enabled", VaultConfig.enabled)),
            docs_root=str(vault_docs_root),
            db_path=str(vault_db_path),
            chunk_chars=max(300, min(6000, int(vlt_raw.get("chunk_chars", VaultConfig.chunk_chars)))),
            chunk_overlap=max(0, min(1500, int(vlt_raw.get("chunk_overlap", VaultConfig.chunk_overlap)))),
            default_search_limit=max(1, min(20, int(vlt_raw.get("default_search_limit", VaultConfig.default_search_limit)))),
            max_chunk_window=max(0, min(3, int(vlt_raw.get("max_chunk_window", VaultConfig.max_chunk_window)))),
            ocr_min_chars_per_page=max(10, int(vlt_raw.get("ocr_min_chars_per_page", VaultConfig.ocr_min_chars_per_page))),
            ocr_min_readable_ratio=max(0.05, min(1.0, float(vlt_raw.get("ocr_min_readable_ratio", VaultConfig.ocr_min_readable_ratio)))),
            ocr_tessdata_dir=str(ocr_tessdata_dir),
            ocr_default_lang=str(vlt_raw.get("ocr_default_lang", VaultConfig.ocr_default_lang)).strip() or "eng",
            ocr_multilang_lang=str(vlt_raw.get("ocr_multilang_lang", VaultConfig.ocr_multilang_lang)).strip() or "eng+ara",
            ocr_multilang_collections=ocr_multilang_collections,
            ocr_dpi=max(150, min(350, int(vlt_raw.get("ocr_dpi", VaultConfig.ocr_dpi)))),
            vision_archival_max_tokens=max(
                128, min(512, int(vlt_raw.get("vision_archival_max_tokens", VaultConfig.vision_archival_max_tokens)))
            ),
            vision_archival_max_dim=max(
                512, min(1280, int(vlt_raw.get("vision_archival_max_dim", VaultConfig.vision_archival_max_dim)))
            ),
            enrich_auto_start=bool(vlt_raw.get("enrich_auto_start", VaultConfig.enrich_auto_start)),
            semantic_enabled=bool(vlt_raw.get("semantic_enabled", VaultConfig.semantic_enabled)),
            embed_model_path=str(embed_model_path),
            embed_model_id=str(vlt_raw.get("embed_model_id", VaultConfig.embed_model_id)).strip()
            or VaultConfig.embed_model_id,
            embed_dtype=str(vlt_raw.get("embed_dtype", VaultConfig.embed_dtype)).strip() or "bfloat16",
            embed_batch_size=max(1, min(64, int(vlt_raw.get("embed_batch_size", VaultConfig.embed_batch_size)))),
            hybrid_rrf_k=max(10, min(200, int(vlt_raw.get("hybrid_rrf_k", VaultConfig.hybrid_rrf_k)))),
            semantic_candidate_k=max(10, min(100, int(vlt_raw.get("semantic_candidate_k", VaultConfig.semantic_candidate_k)))),
        ),
        voice_system_prompt=str(prm_raw.get("voice_system", "")).strip(),
    )