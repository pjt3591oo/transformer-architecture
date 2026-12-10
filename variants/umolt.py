"""U-MoLT (U-shaped MoLT): 메모리를 쌓는 인코더와 예측하는 디코더를 나눕니다."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .common import merge_heads, pick, split_heads
from .molt import MoLTGPT

'''
입력 토큰 → 임베딩
   ↓
인코더 · blocks (MoLT-KV와 동일, loops번 반복)  ──→  z^r (정규화된 루프 출력 = 메모리)
   ↓ 정규화 전 출력                                    │
디코더 · decoder (self-attention 없음)                 │
   ├─ Layer norm → Cross-attention ←───────────────────┘  층마다 자기 enc_kv로 z를 K, V로 변환, j ≤ t
   └─ Layer norm → Feed forward
   ↓
prediction_norm → lm_head → logits

디코더에서 인코더로 돌아가는 경로는 없습니다. 추론할 때 디코더는 마지막 루프에서만 실행됩니다.
'''


class CrossAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads = c.heads
        self.head_dim = c.dim // c.heads
        self.q = nn.Linear(c.dim, c.dim, bias=False)
        self.enc_kv = nn.Linear(c.dim, 2 * c.dim, bias=False)
        self.proj = nn.Linear(c.dim, c.dim, bias=False)
        self.register_buffer('mask', torch.tril(torch.ones(c.context, c.context, dtype=torch.bool)))

    def forward(self, x, z, cache=None):
        length = x.size(1)
        q = split_heads(self.q(x), self.heads)
        k, v = self.enc_kv(z).chunk(2, dim=-1)
        k, v = split_heads(k, self.heads), split_heads(v, self.heads)
        if cache is not None:
            # MoL decoding: 앞선 위치의 KV 뒤에 현재 위치를 붙입니다. 전부 j ≤ t라 마스크가 필요 없습니다.
            k, v = torch.cat((cache[0], k), dim=2), torch.cat((cache[1], v), dim=2)
            scores = q @ k.transpose(-2, -1)
        else:
            scores = (q @ k.transpose(-2, -1)).masked_fill(~self.mask[:length, :length], float('-inf'))
        weights = F.softmax(scores / math.sqrt(self.head_dim), dim=-1)
        return self.proj(merge_heads(weights @ v)), (k, v)


class DecoderBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1 = nn.LayerNorm(c.dim)
        self.attention = CrossAttention(c)
        self.norm2 = nn.LayerNorm(c.dim)
        self.ffn = nn.Sequential(nn.Linear(c.dim, c.dim * 4), nn.GELU(),
                                 nn.Linear(c.dim * 4, c.dim), nn.Dropout(c.dropout))

    def forward(self, x, z, cache=None):
        mixed, cache = self.attention(self.norm1(x), z, cache)
        x = x + mixed
        return x + self.ffn(self.norm2(x)), cache


class UMoLT(MoLTGPT):
    def __init__(self, c):
        super().__init__(c)
        if c.decoder_layers < 1:
            raise ValueError('decoder_layers는 1 이상이어야 합니다.')
        self.decoder = nn.ModuleList(DecoderBlock(c) for _ in range(c.decoder_layers))
        self.prediction_norm = nn.LayerNorm(c.dim)
        self.apply(self._init)

    def predict(self, raw, z, cache=None):
        # 디코더의 흐름은 인코더의 정규화 전 출력에서 시작하고, 메모리 z는 cross-attention으로만 읽습니다.
        x, caches = raw, []
        for index, block in enumerate(self.decoder):
            x, kv = block(x, z, None if cache is None else cache[index])
            caches.append(kv)
        return self.lm_head(self.prediction_norm(x)), caches

    @torch.no_grad()
    def generate(self, ids, count=120, temperature=0.7, top_k=20):
        """Fixed-loop 생성입니다. 인코더는 loops번 돌고, 디코더는 마지막 루프에서만 실행됩니다.
        토큰마다 한 번만 통과하는 generate_mol(MoL, MoL-Hybrid)은 MoLTGPT에서 물려받고,
        그때 디코더의 KV 캐시는 predict가 돌려주는 값으로 이어 붙습니다."""
        self.eval()
        for _ in range(count):
            # 평가 모드에서는 forward가 중간 루프의 디코더 통과를 건너뜁니다.
            logits, _ = self(ids[:, -self.config.context:])
            nxt = pick(logits[:, -1, :], temperature, top_k)  # 마지막 위치의 점수로 다음 토큰 선택
            ids = torch.cat((ids, nxt), dim=1)
        return ids
