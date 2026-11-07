"""One shared DINOv3 encoder with LoRA for paired RGB/thermal InfoNCE."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel


class LoRALinear(nn.Module):
    """Frozen W plus (alpha / rank) * B A; starts exactly at pretrained W."""
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float):
        super().__init__()
        if rank < 1 or alpha <= 0 or not 0 <= dropout < 1:
            raise ValueError("LoRA requires rank >= 1, alpha > 0 and 0 <= dropout < 1")
        self.base = base.requires_grad_(False)
        self.lora_A = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.lora_B = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B) * self.scaling


def inject_lora(backbone: nn.Module, cfg: dict) -> list[str]:
    targets = set(cfg["target_modules"])
    if not targets:
        raise ValueError("lora.target_modules must not be empty")
    replacements = [(name, module) for name, module in backbone.named_modules()
                    if isinstance(module, nn.Linear) and name.rsplit(".", 1)[-1] in targets]
    found = {name.rsplit(".", 1)[-1] for name, _ in replacements}
    if found != targets:
        raise ValueError(f"LoRA target modules not found in backbone: {sorted(targets - found)}")
    for name, module in replacements:
        parent_name, _, attr = name.rpartition(".")
        parent = backbone.get_submodule(parent_name) if parent_name else backbone
        setattr(parent, attr, LoRALinear(module, cfg["rank"], cfg["alpha"], cfg["dropout"]))
    return [name for name, _ in replacements]


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CrossModalDINO(nn.Module):
    """RGB and thermal share all encoder, adapter and projection weights."""
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        if "lora" not in cfg:
            raise ValueError("Expected shared-encoder LoRA config; old dual-encoder checkpoints are incompatible")
        self.backbone = AutoModel.from_pretrained(cfg["model_id"])
        self.backbone.requires_grad_(False)
        self.lora_modules = inject_lora(self.backbone, cfg["lora"])
        if cfg.get("gradient_checkpointing", False):
            # Non-reentrant checkpointing preserves adapter gradients with frozen inputs.
            self.backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        self.head = ProjectionHead(self.backbone.config.hidden_size, cfg["head_hidden_dim"], cfg["embed_dim"])
        t_min, t_init, t_max = cfg["temperature_min"], cfg["temperature_init"], cfg["temperature_max"]
        if not 0 < t_min <= t_init <= t_max:
            raise ValueError("Require 0 < temperature_min <= temperature_init <= temperature_max")
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / t_init)))
        self.logit_scale_min = math.log(1.0 / t_max)
        self.logit_scale_max = math.log(1.0 / t_min)

    def backbone_features(self, pixel_values: torch.Tensor, modality: str) -> torch.Tensor:
        if modality not in ("rgb", "thermal"):
            raise ValueError(f"Unknown modality: {modality}")
        output = self.backbone(pixel_values=pixel_values)
        pooled = getattr(output, "pooler_output", None)
        return pooled if pooled is not None else output.last_hidden_state[:, 0]

    def encode_rgb(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.head(self.backbone_features(x, "rgb")).float(), dim=-1)

    def encode_thermal(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.head(self.backbone_features(x, "thermal")).float(), dim=-1)

    def forward(self, rgb: torch.Tensor, thermal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encode_rgb(rgb), self.encode_thermal(thermal)

    def temperature_scale(self) -> torch.Tensor:
        return self.logit_scale.clamp(self.logit_scale_min, self.logit_scale_max).exp()

    def trainable_state_dict(self) -> dict:
        """Save adapters, shared projection head and temperature; omit frozen weights."""
        names = {name for name, parameter in self.named_parameters() if parameter.requires_grad}
        return {key: value.detach().cpu() for key, value in self.state_dict().items() if key in names}

    def load_trainable_state_dict(self, state: dict) -> None:
        expected = {name for name, parameter in self.named_parameters() if parameter.requires_grad}
        if set(state) != expected:
            raise RuntimeError(f"Incompatible LoRA checkpoint: missing={sorted(expected - set(state))[:5]}, "
                               f"unexpected={sorted(set(state) - expected)[:5]}")
        self.load_state_dict(state, strict=False)


def symmetric_info_nce(z_a: torch.Tensor, z_b: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Matched diagonal positives; other pairs are negatives, in both directions."""
    if z_a.ndim != 2 or z_a.shape != z_b.shape or z_a.size(0) < 2:
        raise ValueError("InfoNCE needs matching [batch, dim] embeddings with batch >= 2")
    logits = scale.float() * (z_a.float() @ z_b.float().t())
    labels = torch.arange(z_a.size(0), device=z_a.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


def build_param_groups(model: CrossModalDINO, train_cfg: dict) -> list[dict]:
    groups = []
    def add(named, lr, name):
        named = [(key, p) for key, p in named if p.requires_grad]
        for decay in (True, False):
            parameters = [p for key, p in named if (p.ndim > 1) == decay]
            if parameters:
                groups.append({"params": parameters, "lr": lr,
                               "weight_decay": train_cfg["weight_decay"] if decay else 0.0,
                               "name": name + ("/decay" if decay else "/no_decay")})
    add(model.backbone.named_parameters(), train_cfg["lora_lr"], "lora")
    add(model.head.named_parameters(), train_cfg["head_lr"], "head")
    groups.append({"params": [model.logit_scale], "lr": train_cfg["head_lr"],
                   "weight_decay": 0.0, "name": "logit_scale"})
    ids = [id(p) for group in groups for p in group["params"]]
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    if len(ids) != len(set(ids)) or set(ids) != expected:
        raise RuntimeError("Optimizer groups must contain every trainable parameter exactly once")
    return groups
