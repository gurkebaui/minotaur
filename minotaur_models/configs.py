"""Zentrale Konfigurationen für Modell A, Modell B und Run 2 (skalierbar von test_small bis 3B / H100)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class HardwareProfile:
    """Hardware-spezifische Flags (1:1 umschaltbar zwischen RTX 4060 Ti sm_89 und H100 sm_90)."""

    name: str = "rtx4060ti"  # "rtx4060ti" | "h100"
    use_flash_attn: bool = True
    use_fused_ops: bool = True
    use_compile: bool = True
    compile_mode: str = "default"
    use_cce: bool = True
    cce_chunk_size: int = 1024
    use_selective_ckpt: bool = True
    precision_mode: str = "pure_bf16_sr"  # "pure_bf16_sr" | "bf16_master"
    use_lomo_hook: bool = True

    @classmethod
    def for_target(cls, target: str) -> "HardwareProfile":
        if target == "rtx4060ti":
            return cls(
                name="rtx4060ti",
                use_selective_ckpt=True,
                precision_mode="pure_bf16_sr",
                use_lomo_hook=False,
                cce_chunk_size=1024,
            )
        if target == "h100":
            return cls(
                name="h100",
                use_selective_ckpt=False,
                precision_mode="pure_bf16_sr",
                use_lomo_hook=False,
                cce_chunk_size=2048,
            )
        raise ValueError(f"Unbekanntes Hardware-Profil: {target!r}")


@dataclass
class BaseMinotaurConfig:
    """Gemeinsamer empirisch validierter Backbone (0b + 1a + 2a + 3a)."""

    # Architektur (~67M CoLA + 268M UltraMemV2 als test_small; ~600M + 2.4B als target_3b)
    vocab_size: int = 50304
    d_model: int = 768
    n_layers: int = 16
    n_heads: int = 12
    n_kv_heads: int = 4
    mlp_dim: int = 3072
    max_seq_len: int = 1024
    rope_base: float = 10000.0
    partial_rope_frac: float = 0.5
    rms_norm_eps: float = 1e-6
    use_mup: bool = True
    mup_base_width: int = 256
    mup_base_head_dim: int = 64

    # Validierte Backbone-Features
    use_qk_norm: bool = True
    activation: str = "swiglu"
    use_doc_masking: bool = True
    use_cola: bool = False
    cola_rank_ratio: float = 0.35
    cola_rank_override: int | None = None
    cola_use_silu: bool = False
    cola_in_conv: bool = False
    use_lfm3_hybrid: bool = True
    conv_kernel_size: int = 7
    swa_window: int = 256
    use_head_gating: bool = True
    use_mla: bool = True
    mla_kv_lora_rank: int = 192

    # UltraMemV2 (L2-Keys + 1 vektorisierter Gather)
    use_ultramem: bool = True
    ultramem_keys_sqrt: int = 256
    ultramem_num_tables: int = 2
    ultramem_top_k: int = 16
    ultramem_val_dim: int = 512
    ultramem_layers: list[int] = field(default_factory=lambda: [5, 11])
    ultramem_l2_keys: bool = True
    ultramem_value_lr_mult: float = 8.0
    ultramem_key_dropout: float = 0.05
    ultramem_key_dropout_frac: float = 0.05

    # Optimizer & Schedule (Spektrales muP-Muon + Polar Express + CWD=0.1 + FP32-CPU-EMA)
    optimizer_type: str = "muon_8bit"  # "muon_8bit" | "adamw"
    lr: float = 3e-4
    muon_lr: float = 0.01
    weight_decay: float = 0.1
    muon_weight_decay: float = 0.1
    muon_use_polar_express: bool = True
    muon_cautious_wd: bool = True
    muon_fp32_momentum: bool = True
    grad_clip: float = 1.0
    use_wsd: bool = True
    wsd_warmup_frac: float = 0.05
    wsd_decay_frac: float = 0.10
    use_ema: bool = True
    ema_decay: float = 0.995
    ema_update_every: int = 10

    # Training & Hardware
    tokenizer_name: str = "gpt2"
    scale: str = "test_small"
    seq_len: int = 1024
    batch_size: int = 4
    grad_accum_steps: int = 1
    max_minutes: float = 60.0
    max_steps: int = 200_000
    eval_every_steps: int = 200
    log_every_steps: int = 20
    save_every_steps: int = 500
    seed: int = 42
    hardware: HardwareProfile = field(default_factory=HardwareProfile)

    def apply_hardware(self, target: str) -> None:
        self.hardware = HardwareProfile.for_target(target)
        if target == "h100" and self.scale == "target_3b":
            self.batch_size = max(self.batch_size, 8)
            self.grad_accum_steps = 1

    def apply_scale(self, scale: str) -> None:
        self.scale = scale
        if scale == "proxy_150m":
            self.vocab_size = 32768
            self.d_model = 768
            self.n_layers = 16
            self.n_heads = 12
            self.n_kv_heads = 4
            self.mlp_dim = 2048
            self.cola_rank_ratio = 0.35
            self.mla_kv_lora_rank = 192
            self.swa_window = 256
            self.max_seq_len = 1024
            self.seq_len = 1024
            self.batch_size = 8
            self.grad_accum_steps = 4
            self.ultramem_keys_sqrt = 256
            self.ultramem_num_tables = 2
            self.ultramem_top_k = 16
            self.ultramem_val_dim = 512
            self.ultramem_layers = [5, 11]
            return
        if scale == "test_small":
            self.d_model = 768
            self.n_layers = 16
            self.n_heads = 12
            self.n_kv_heads = 4
            self.mlp_dim = 3072
            self.cola_rank_ratio = 0.25
            self.mla_kv_lora_rank = 192
            self.swa_window = 256
            self.max_seq_len = 1024
            self.seq_len = 1024
            self.batch_size = 4
            self.grad_accum_steps = 1
            self.ultramem_keys_sqrt = 512
            self.ultramem_num_tables = 1
            self.ultramem_top_k = 16
            self.ultramem_val_dim = 512
            self.ultramem_layers = [5, 11]
            return
        if scale == "mid_500m":
            self.d_model = 1024
            self.n_layers = 20
            self.n_heads = 16
            self.n_kv_heads = 4
            self.mlp_dim = 4096
            self.cola_rank_ratio = 0.30
            self.mla_kv_lora_rank = 256
            self.swa_window = 256
            self.max_seq_len = 1024
            self.seq_len = 1024
            self.batch_size = 4
            self.grad_accum_steps = 1
            self.ultramem_keys_sqrt = 768
            self.ultramem_num_tables = 1
            self.ultramem_top_k = 16
            self.ultramem_val_dim = 640
            self.ultramem_layers = [7, 15]
            return
        if scale == "target_3b":
            self.d_model = 2048
            self.n_layers = 28
            self.n_heads = 16
            self.n_kv_heads = 4
            self.mlp_dim = 8192
            self.cola_rank_ratio = 0.35
            self.mla_kv_lora_rank = 384
            self.swa_window = 512
            self.max_seq_len = 2048
            self.seq_len = 2048
            self.batch_size = 2
            self.grad_accum_steps = 2
            self.muon_fp32_momentum = False
            self.ultramem_keys_sqrt = 1024
            self.ultramem_num_tables = 1
            self.ultramem_top_k = 16
            self.ultramem_val_dim = 1152
            self.ultramem_layers = [7, 19]
            return
        raise ValueError(f"Unbekanntes Scale-Preset: {scale!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ModelAConfig(BaseMinotaurConfig):
    """Modell A: Externe Modelle erlaubt (Warm-Start / Pruning + Offline Top-K Distillation)."""

    model_variant: str = "model_a"
    warm_start_path: str | None = None
    warm_start_mode: str = "auto"  # "auto" | "exact" | "hyperclone_gstack" | "minitron_prune"
    warm_start_hf: str | None = None
    sparse_upcycle_ultramem: bool = True

    use_offline_distill: bool = False
    teacher_model_name: str | None = None
    distill_top_k: int = 16
    distill_max_chunks: int = 1024
    distill_mix_prob: float = 0.5
    distill_batch_size: int = 4
    distill_load_in_4bit: bool = True
    distill_alpha: float = 0.5
    distill_temp: float = 2.0


@dataclass
class ModelBConfig(BaseMinotaurConfig):
    """Modell B: Strikt 100% From Scratch (optional Self-Growth via HyperCloning + GStack)."""

    model_variant: str = "model_b"
    use_self_growth: bool = False
    growth_stage1_width_div: int = 2
    growth_stage1_depth_div: int = 2
    growth_split_frac: float = 0.40
    seq_len_warmup: bool = False


@dataclass
class Run2Config(BaseMinotaurConfig):
    """Spezifikation für Run 2 (Huginn Sandwich Loop + MoR + optional Modul E4 LFM3-YOCO)."""

    model_variant: str = "run2"
    upcycle_from: str | None = None
    prelude_layers: int = 4
    core_layers: int = 8
    coda_layers: int = 4
    min_loops: int = 1
    max_loops: int = 4
    max_supported_loops: int = 8
    loop_warmup_frac: float = 0.25
    upcycle_backbone_lr_scale: float = 0.25
    loop_adapter_lr_mult: float = 5.0
    tbptt_k: int = 1  # Exp 5b: k=1 für +9.6% Speed bei minimalem BPB-Delta
    use_input_injection: bool = True
    use_true_zero_tanh_gate: bool = True  # Verbessert gegenüber sigmoid(0)=0.5 aus minotaur_exp
    use_step_embeddings: bool = True
    use_per_loop_rmsnorm: bool = True
    use_mor: bool = True
    mor_capacity: float = 0.35
    use_yoco_conv_core: bool = True  # Modul E4 (Exp 6a)

    def apply_scale(self, scale: str) -> None:
        super().apply_scale(scale)
        if scale == "test_small":
            self.prelude_layers, self.core_layers, self.coda_layers = 4, 8, 4
        elif scale == "mid_500m":
            self.prelude_layers, self.core_layers, self.coda_layers = 4, 12, 4
        elif scale == "target_3b":
            self.prelude_layers, self.core_layers, self.coda_layers = 8, 12, 8
