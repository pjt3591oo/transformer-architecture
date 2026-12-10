"""MoE (Mixture of Experts): feed forward 자리만 "라우터 + expert 묶음"으로 바꿉니다."""
import torch
from torch import nn
from torch.nn import functional as F
from model import MiniGPT
from .common import pick

'''
Layer norm → Self-attention → +      ← 여기까지 dense와 동일
   ↓
Layer norm
   ↓
라우터 · router            각 토큰마다 expert 점수 [experts]
   ├─ 상위 active_experts개만 선택 (토큰마다 선택이 다름)
   └─ 선택된 점수만 Softmax → 가중치
   ↓
선택된 expert만 계산 → 가중합 → +
'''


class MoEFeedForward(nn.Module):
    def __init__(self, c):
        super().__init__()
        if not 1 <= c.active_experts <= c.experts:
            raise ValueError('active_experts는 1 이상 experts 이하여야 합니다.')
        self.active = c.active_experts
        self.router = nn.Linear(c.dim, c.experts, bias=False)
        # expert 하나는 dense 블록의 FFN과 같은 모양입니다.
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(c.dim, c.dim * 4), nn.GELU(),
                          nn.Linear(c.dim * 4, c.dim), nn.Dropout(c.dropout))
            for _ in range(c.experts))
        self.last_load = None  # 직전 forward에서 expert별로 배정된 토큰 수

    def forward(self, x):
        batch, length, dim = x.shape
        tokens = x.reshape(-1, dim)                              # [B*T, D] 토큰 단위로 펼칩니다.
        top, chosen = self.router(tokens).topk(self.active, dim=-1)
        weights = F.softmax(top, dim=-1)                         # 선택된 expert끼리만 정규화
        out = torch.zeros_like(tokens)
        load = []
        for index, expert in enumerate(self.experts):
            rows, slot = (chosen == index).nonzero(as_tuple=True)
            load.append(rows.numel())
            if rows.numel():
                # 이 expert를 고른 토큰만 통과시킵니다. 고르지 않은 토큰에는 계산이 일어나지 않습니다.
                out = out.index_add(0, rows, weights[rows, slot].unsqueeze(-1) * expert(tokens[rows]))
        self.last_load = load
        return out.view(batch, length, dim)


class MoEGPT(MiniGPT):
    """총 파라미터는 dense보다 크지만 토큰 하나가 쓰는 FFN 파라미터는 active_experts개 분량입니다.
    교육용이라 expert 쏠림을 막는 load balancing 보조 loss는 넣지 않았습니다."""

    def __init__(self, c):
        super().__init__(c)
        for block in self.blocks:
            block.ffn = MoEFeedForward(c)
        self.apply(self._init)

    @torch.no_grad()
    def generate(self, ids, count=120, temperature=0.7, top_k=20):
        """생성 루프는 dense와 같습니다. 달라지는 것은 forward 안에서 토큰마다 고른 expert만 계산된다는 점입니다."""
        self.eval()
        for _ in range(count):
            # KV cache 없이 최근 context를 매번 다시 계산합니다. 라우터도 매번 expert를 다시 고릅니다.
            logits, _ = self(ids[:, -self.config.context:])
            nxt = pick(logits[:, -1, :], temperature, top_k)  # 마지막 위치의 점수로 다음 토큰 선택
            ids = torch.cat((ids, nxt), dim=1)
        return ids
