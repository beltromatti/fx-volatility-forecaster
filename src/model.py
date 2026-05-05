"""
FX Volatility Forecaster - model architecture  (v2: multi-asset).

Three stages stacked together. Sized to ~20M parameters by config.yaml.

Stage 1  -  FlatBlockEncoder
    Each of the 168 hourly blocks is a single FLAT vector of
    n_symbols * (12+4+2+1) * 5 = 950 scalars (raw OHLCV across all
    symbols for that hour, normalised per-symbol against each symbol's
    own anchor 1h close). One shared MLP (~5.8M params) compresses each
    flat block into a d_model token. The 168 hours are processed in
    parallel by collapsing them onto the batch axis -- no information
    leaks between hours at this stage; the transformer self-attention
    handles cross-hour mixing.

Stage 2  -  TimeTransformer
    Pre-norm GELU encoder over 169 tokens (168 block tokens + 1 query
    token holding the target-asset embedding). Three additive embeddings
    are summed onto every input token:
      - learned positional (where in the window)
      - hour-of-day (UTC clock)
      - day-of-week (Mon..Sun)
    The asset-id embedding for the target symbol is also summed onto
    EVERY block token (light conditioning everywhere) AND it is the
    full content of a dedicated query token at the end of the sequence.

Stage 3  -  HorizonHead
    Reads the OUTPUT of the query token only and emits 24 continuous
    log-return predictions, one per hour ahead.

The 'B-Block' multi-asset choice (instead of 'B-Token' = N parallel
sequences) keeps attention quadratic in 168 rather than 168*N, while
the FlatBlockEncoder absorbs all cross-asset microstructure at the
intra-hour scale.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Flat per-block encoder
# =============================================================================

class FlatBlockEncoder(nn.Module):
    """MLP that compresses one block (= 950-scalar flat vector) into one
    d_model token. Weights are shared across all 168 blocks of all
    samples by collapsing (B, n_blocks) -> (B*n_blocks) on the input."""

    def __init__(self, in_dim: int, hidden_dims: List[int], out_dim: int,
                 dropout: float, activation: str):
        super().__init__()
        if activation.lower() != "gelu":
            raise ValueError(f"only gelu activation is implemented, got {activation!r}")

        layers: List[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.GELU(), nn.Dropout(dropout)]
            prev = h
        layers += [nn.Linear(prev, out_dim)]
        self.mlp = nn.Sequential(*layers)
        self.out_norm = nn.LayerNorm(out_dim)
        self.in_dim = in_dim
        self.out_dim = out_dim

    def forward(self, blocks_flat: torch.Tensor) -> torch.Tensor:
        # blocks_flat: (B, n_blocks, in_dim)
        B, N, D = blocks_flat.shape
        if D != self.in_dim:
            raise ValueError(f"flat block dim {D} != configured in_dim {self.in_dim}")
        h = blocks_flat.reshape(B * N, D)
        h = self.mlp(h)
        h = self.out_norm(h)
        return h.reshape(B, N, -1)


# =============================================================================
# Transformer trunk  (with positional + calendar + asset-id + query token)
# =============================================================================

def _sinusoidal_pos(n_positions: int, d_model: int) -> torch.Tensor:
    pe = torch.zeros(n_positions, d_model)
    pos = torch.arange(n_positions, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32)
        * (-(torch.log(torch.tensor(10000.0)) / d_model))
    )
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class TimeTransformer(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_layers: int,
        ffn_dim: int,
        dropout: float,
        activation: str,
        norm_first: bool,
        max_positions: int,
        use_learned_positional: bool,
        n_blocks: int,                          # 168
        calendar_enabled: bool,
        hour_of_day_categories: int,
        day_of_week_categories: int,
        asset_id_enabled: bool,
        n_symbols: int,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_positions = max_positions
        self.n_blocks = n_blocks
        self._learned_pos = use_learned_positional
        self.calendar_enabled = calendar_enabled
        self.asset_id_enabled = asset_id_enabled

        if use_learned_positional:
            self.pos_emb = nn.Embedding(max_positions, d_model)
        else:
            self.register_buffer(
                "pos_emb_buf",
                _sinusoidal_pos(max_positions, d_model),
                persistent=False,
            )

        if calendar_enabled:
            self.hour_emb = nn.Embedding(hour_of_day_categories, d_model)
            self.dow_emb = nn.Embedding(day_of_week_categories, d_model)

        if asset_id_enabled:
            # Shared embedding used both as light conditioning on every
            # block token AND as the dedicated query token at position N.
            self.asset_emb = nn.Embedding(n_symbols, d_model)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=ffn_dim,
            dropout=dropout, activation=activation,
            batch_first=True, norm_first=norm_first,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.final_norm = nn.LayerNorm(d_model)

    def _pos(self, length: int, device) -> torch.Tensor:
        if self._learned_pos:
            ids = torch.arange(length, device=device)
            return self.pos_emb(ids)
        return self.pos_emb_buf[:length]

    def forward(
        self,
        block_tokens: torch.Tensor,                          # (B, N=168, d)
        target_symbol_id: Optional[torch.Tensor] = None,     # (B,) long
        hour_of_day: Optional[torch.Tensor] = None,          # (B, N)
        day_of_week: Optional[torch.Tensor] = None,          # (B, N)
    ) -> torch.Tensor:
        B, N, _ = block_tokens.shape
        if N != self.n_blocks:
            raise ValueError(f"got {N} block tokens but n_blocks is {self.n_blocks}")

        # Asset embeddings
        asset_per_token: Optional[torch.Tensor] = None
        query_token: Optional[torch.Tensor] = None
        if self.asset_id_enabled:
            if target_symbol_id is None:
                raise ValueError("asset_id_enabled=True but target_symbol_id is None")
            ae = self.asset_emb(target_symbol_id)             # (B, d)
            asset_per_token = ae.unsqueeze(1)                 # (B, 1, d) broadcasts to (B, N, d)
            query_token = ae.unsqueeze(1)                     # (B, 1, d) the query

        # Build the input: 168 block tokens + (optional) 1 query token = 169
        if self.asset_id_enabled:
            assert query_token is not None
            tokens = torch.cat([block_tokens, query_token], dim=1)   # (B, N+1, d)
            seq_len = N + 1
        else:
            tokens = block_tokens
            seq_len = N

        # Positional embedding (covers all seq_len positions)
        tokens = tokens + self._pos(seq_len, tokens.device).unsqueeze(0)

        # Calendar + asset conditioning are added ONLY to the block-token positions
        # (positions 0..N-1). The query token (position N) keeps just pos+asset content.
        if self.calendar_enabled:
            if hour_of_day is None or day_of_week is None:
                raise ValueError("calendar_enabled=True but hod/dow not supplied")
            tokens[:, :N, :] = tokens[:, :N, :] \
                + self.hour_emb(hour_of_day) \
                + self.dow_emb(day_of_week)

        if self.asset_id_enabled:
            assert asset_per_token is not None
            tokens[:, :N, :] = tokens[:, :N, :] + asset_per_token

        h = self.encoder(tokens)
        h = self.final_norm(h)
        return h


# =============================================================================
# Output head  (reads only the query token)
# =============================================================================

class HorizonHead(nn.Module):
    def __init__(self, d_model: int, hidden_dims: List[int], horizon: int, dropout: float):
        super().__init__()
        layers: List[nn.Module] = []
        prev = d_model
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.GELU(), nn.Dropout(dropout)]
            prev = h
        layers += [nn.Linear(prev, horizon)]
        self.mlp = nn.Sequential(*layers)
        self.horizon = horizon

    def forward(self, query_token_out: torch.Tensor) -> torch.Tensor:
        # query_token_out: (B, d_model)
        return self.mlp(query_token_out)


# =============================================================================
# End-to-end model
# =============================================================================

@dataclass
class ModelGeometry:
    n_symbols: int
    n_blocks: int
    horizon: int
    d_model: int
    block_input_size: int
    asset_id_enabled: bool


class QFEModel(nn.Module):
    """FlatBlockEncoder + TimeTransformer + HorizonHead (asset-conditioned)."""

    def __init__(self, cfg, n_symbols: int, n_macro: int = 0, n_event_cols: int = 0,
                 n_har_features: int = 0):
        super().__init__()
        cfg_model = cfg.section("model")
        n_blocks = int(cfg_model.req("context_days")) * int(cfg_model.req("hours_per_day"))
        horizon = int(cfg_model.req("prediction_horizon_hours"))
        n_features = int(cfg_model.req("features_per_candle"))
        cph = {k: int(v) for k, v in cfg_model.section("candles_per_hour").items()}
        # block input = OHLCV (n_symbols * sum(cph) * features) + macro + event + har
        block_input_size = (
            n_symbols * sum(cph.values()) * n_features
            + n_macro + n_event_cols + n_har_features
        )

        # ---- input module ----
        im = cfg_model.section("input_module")
        d_model = int(im.req("output_dim"))
        self.encoder = FlatBlockEncoder(
            in_dim=block_input_size,
            hidden_dims=list(im.req("hidden_dims")),
            out_dim=d_model,
            dropout=float(im.req("dropout")),
            activation=str(im.req("activation")),
        )

        # ---- transformer ----
        tr = cfg_model.section("transformer")
        if int(tr.req("d_model")) != d_model:
            raise ValueError(
                f"transformer.d_model ({tr.req('d_model')}) "
                f"!= input_module.output_dim ({d_model})"
            )
        cal = cfg_model.section("calendar_features")
        ai = cfg_model.section("asset_id")
        seq_needed = n_blocks + (1 if bool(ai.req("enabled")) else 0)
        if int(tr.req("max_positions")) < seq_needed:
            raise ValueError(
                f"transformer.max_positions ({tr.req('max_positions')}) "
                f"< required sequence length ({seq_needed})"
            )

        self.transformer = TimeTransformer(
            d_model=d_model,
            n_heads=int(tr.req("n_heads")),
            n_layers=int(tr.req("n_layers")),
            ffn_dim=int(tr.req("ffn_dim")),
            dropout=float(tr.req("dropout")),
            activation=str(tr.req("activation")),
            norm_first=bool(tr.req("norm_first")),
            max_positions=int(tr.req("max_positions")),
            use_learned_positional=bool(tr.req("use_learned_positional")),
            n_blocks=n_blocks,
            calendar_enabled=bool(cal.req("enabled")),
            hour_of_day_categories=int(cal.req("hour_of_day_categories")),
            day_of_week_categories=int(cal.req("day_of_week_categories")),
            asset_id_enabled=bool(ai.req("enabled")),
            n_symbols=n_symbols,
        )

        # ---- output head ----
        oh = cfg_model.section("output_head")
        self.head = HorizonHead(
            d_model=d_model,
            hidden_dims=list(oh.req("hidden_dims")),
            horizon=horizon,
            dropout=float(oh.req("dropout")),
        )

        self.geometry = ModelGeometry(
            n_symbols=n_symbols,
            n_blocks=n_blocks,
            horizon=horizon,
            d_model=d_model,
            block_input_size=block_input_size,
            asset_id_enabled=bool(ai.req("enabled")),
        )

    def forward(
        self,
        blocks_flat: torch.Tensor,                            # (B, n_blocks, block_input_size)
        target_symbol_id: Optional[torch.Tensor] = None,      # (B,) long
        hour_of_day: Optional[torch.Tensor] = None,           # (B, n_blocks)
        day_of_week: Optional[torch.Tensor] = None,           # (B, n_blocks)
    ) -> torch.Tensor:
        # 1) compress blocks
        z = self.encoder(blocks_flat)                          # (B, N, d)
        # 2) transformer (returns (B, N+1, d) when asset_id_enabled, else (B, N, d))
        h = self.transformer(z, target_symbol_id=target_symbol_id,
                             hour_of_day=hour_of_day, day_of_week=day_of_week)
        # 3) read the query token (last position) if asset_id_enabled, else last block.
        if self.geometry.asset_id_enabled:
            q = h[:, -1, :]
        else:
            q = h[:, -1, :]
        return self.head(q)                                    # (B, horizon)

    @staticmethod
    def predictions_to_prices(log_returns: torch.Tensor, anchor_prices: torch.Tensor) -> torch.Tensor:
        return anchor_prices.unsqueeze(-1) * torch.exp(log_returns)


# =============================================================================
# Pretty parameter breakdown
# =============================================================================

def parameter_breakdown(model: QFEModel) -> List[tuple]:
    rows = []
    for name, module in [
        ("input_module", model.encoder),
        ("transformer",  model.transformer),
        ("output_head",  model.head),
    ]:
        n = sum(p.numel() for p in module.parameters())
        rows.append((name, n))
    rows.append(("TOTAL", sum(p.numel() for p in model.parameters())))
    return rows
