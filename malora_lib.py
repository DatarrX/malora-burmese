import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def parallel_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    L = a.shape[1]
    d = 1
    while d < L:
        a_prev = a[:, :-d]
        b_prev = b[:, :-d]
        a_curr = a[:, d:]
        b_curr = b[:, d:]
        b = torch.cat([b[:, :d], a_curr * b_prev + b_curr], dim=1)
        a = torch.cat([a[:, :d], a_curr * a_prev], dim=1)
        d <<= 1
    return b


class LoRALinear(nn.Module):
    def __init__(self, base_layer: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.05):
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad = False

        self.r = r
        self.scaling = alpha / r
        self.dropout = nn.Dropout(dropout)
        self.lora_A = nn.Linear(base_layer.in_features, r, bias=False, dtype=torch.float32)
        self.lora_B = nn.Linear(r, base_layer.out_features, bias=False, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        with torch.amp.autocast("cuda", enabled=False):
            x_fp32 = self.dropout(x).to(torch.float32)
            delta = self.lora_B(self.lora_A(x_fp32)) * self.scaling
        return base_out + delta.to(base_out.dtype)


class GatedLoRALinear(nn.Module):
    def __init__(self, base_layer: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.05):
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad = False

        self.r = r
        self.scaling = alpha / r
        self.dropout = nn.Dropout(dropout)
        self.lora_A = nn.Linear(base_layer.in_features, r, bias=False, dtype=torch.float32)
        self.lora_B = nn.Linear(r, base_layer.out_features, bias=False, dtype=torch.float32)

        # stateless token-wise MLP gate matched to MaLoRA param budget
        self.gate_up = nn.Linear(r, 2 * r, bias=True, dtype=torch.float32)
        self.gate_down = nn.Linear(2 * r, r, bias=True, dtype=torch.float32)

        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        nn.init.kaiming_uniform_(self.gate_up.weight, a=math.sqrt(5))
        nn.init.zeros_(self.gate_up.bias)
        nn.init.normal_(self.gate_down.weight, std=1e-2)
        nn.init.zeros_(self.gate_down.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        with torch.amp.autocast("cuda", enabled=False):
            x_fp32 = self.dropout(x).to(torch.float32)
            z = self.lora_A(x_fp32)
            gate = 1.0 + torch.tanh(self.gate_down(F.silu(self.gate_up(z))))
            delta = self.lora_B(z * gate) * self.scaling
        return base_out + delta.to(base_out.dtype)


class MaLoRALinear(nn.Module):
    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 16,
        alpha: float = 32.0,
        d_state: int = 8,
        d_conv: int = 5,
        dropout: float = 0.05,
        bidirectional: bool = False,
        mask_holder: dict = None,
    ):
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad = False

        self.r = r
        self.d_state = d_state
        self.d_conv = d_conv
        self.scaling = alpha / r
        self.bidirectional = bidirectional
        self.mask_holder = mask_holder if mask_holder is not None else {}
        self.record_gates = False
        self.last_gate_mean = None

        self.dropout = nn.Dropout(dropout)
        self.lora_A = nn.Linear(base_layer.in_features, r, bias=False, dtype=torch.float32)
        self.lora_B = nn.Linear(r, base_layer.out_features, bias=False, dtype=torch.float32)

        pad = d_conv - 1 if not bidirectional else d_conv // 2
        self.conv1d = nn.Conv1d(r, r, kernel_size=d_conv, groups=r, padding=pad, dtype=torch.float32)
        self.dt_proj = nn.Linear(r, r, bias=True, dtype=torch.float32)
        self.B_proj = nn.Linear(r, d_state, bias=False, dtype=torch.float32)
        self.C_proj = nn.Linear(r, d_state, bias=False, dtype=torch.float32)
        self.gate_proj = nn.Linear(r, r, bias=True, dtype=torch.float32)

        A_init = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).repeat(r, 1)
        self.A_log = nn.Parameter(torch.log(A_init))
        self.D = nn.Parameter(torch.ones(r, dtype=torch.float32))

        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        nn.init.normal_(self.gate_proj.weight, std=1e-2)
        nn.init.zeros_(self.gate_proj.bias)
        nn.init.constant_(self.dt_proj.bias, -2.0)

    def _ssm_step(self, u: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        B_sz, L, _ = u.shape
        dt = F.softplus(self.dt_proj(u))
        A = torch.exp(self.A_log.clamp(min=-4.0, max=4.0))
        dt_A = torch.einsum("blr,rn->blrn", dt, A).clamp(max=20.0)
        a_bar = torch.exp(-dt_A)

        B_t = self.B_proj(u)
        C_t = self.C_proj(u)
        b_bar_x = torch.einsum("blr,bln->blrn", dt * u, B_t)

        if mask is not None and mask.shape[0] == B_sz and mask.shape[1] == L:
            m = mask.to(dtype=torch.float32, device=u.device)[:, :, None, None]
            a_bar = a_bar * m
            b_bar_x = b_bar_x * m

        h_fwd = parallel_scan(a_bar, b_bar_x)
        y = torch.einsum("blrn,bln->blr", h_fwd, C_t)

        if self.bidirectional:
            h_bwd = parallel_scan(a_bar.flip(1), b_bar_x.flip(1))
            y_bwd = torch.einsum("blrn,bln->blr", h_bwd, C_t.flip(1)).flip(1)
            y = 0.5 * (y + y_bwd)

        return y + u * self.D

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        with torch.amp.autocast("cuda", enabled=False):
            x_fp32 = self.dropout(x).to(torch.float32)
            z = self.lora_A(x_fp32)
            L = z.shape[1]

            u = self.conv1d(z.transpose(1, 2))
            if not self.bidirectional:
                u = u[:, :, :L]
            u = F.silu(u.transpose(1, 2))

            mask = self.mask_holder.get("mask", None)
            s = self._ssm_step(u, mask=mask)
            gate = 1.0 + torch.tanh(self.gate_proj(s))

            if self.record_gates:
                self.last_gate_mean = gate.mean(dim=-1).detach().cpu()

            delta = self.lora_B(z * gate) * self.scaling

        return base_out + delta.to(base_out.dtype)


def _get_parent_module(model: nn.Module, full_name: str):
    parts = full_name.split(".")
    parent = model
    for p in parts[:-1]:
        parent = getattr(parent, p)
    return parent, parts[-1]


def get_target_modules(model_type: str):
    if model_type == "qwen":
        return ["q_proj", "k_proj", "v_proj", "o_proj"]
    if model_type == "xlmr":
        return [
            "attention.self.query",
            "attention.self.key",
            "attention.self.value",
            "attention.output.dense",
        ]
    raise ValueError(f"unknown model_type: {model_type}")


def inject_adapters(
    model: nn.Module,
    adapter_type: str,
    target_suffixes: list,
    r: int = 16,
    alpha: float = 32.0,
    d_state: int = 8,
    d_conv: int = 5,
    dropout: float = 0.05,
    bidirectional: bool = False,
):
    for p in model.parameters():
        p.requires_grad = False

    if adapter_type == "none":
        return model, {}

    mask_holder = {"mask": None}

    def _mask_hook(module, args, kwargs):
        mask_holder["mask"] = kwargs.get("attention_mask", None)

    model.register_forward_pre_hook(_mask_hook, with_kwargs=True)

    replaced = 0
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and any(name.endswith(s) for s in target_suffixes):
            parent, attr = _get_parent_module(model, name)
            if adapter_type == "lora":
                wrapped = LoRALinear(mod, r=r, alpha=alpha, dropout=dropout)
            elif adapter_type == "gated_lora":
                wrapped = GatedLoRALinear(mod, r=r, alpha=alpha, dropout=dropout)
            elif adapter_type == "malora":
                wrapped = MaLoRALinear(
                    mod,
                    r=r,
                    alpha=alpha,
                    d_state=d_state,
                    d_conv=d_conv,
                    dropout=dropout,
                    bidirectional=bidirectional,
                    mask_holder=mask_holder,
                )
            else:
                raise ValueError(f"unknown adapter_type: {adapter_type}")
            setattr(parent, attr, wrapped)
            replaced += 1

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return model, {
        "replaced_layers": replaced,
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": round(100.0 * trainable / total, 4),
    }


def get_adapter_state_dict(model: nn.Module) -> dict:
    return {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}
