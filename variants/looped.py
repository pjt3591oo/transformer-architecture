"""Looped Transformer: 같은 블록 묶음을 가중치를 공유한 채 loops번 통과합니다."""
import torch
from model import MiniGPT
from .common import cross_entropy, embed, pick


class LoopedGPT(MiniGPT):
    """파라미터 수는 dense와 같고 실효 깊이는 layers × loops입니다.
    다음 루프가 물려받는 것은 직전 루프의 최종 출력 하나뿐이고, 토큰마다 스택을 loops번 통과합니다."""

    def forward(self, ids, targets=None):
        x = embed(self, ids)
        for _ in range(self.config.loops):
            x = self.blocks(x)  # 블록 출력이 그대로 블록 입구로 되돌아갑니다.
        logits = self.lm_head(self.norm(x))
        return logits, None if targets is None else cross_entropy(logits, targets)

    @torch.no_grad()
    def generate(self, ids, count=120, temperature=0.7, top_k=20):
        """새 토큰 하나를 만들 때마다 forward가 블록 묶음을 loops번 통과합니다. dense보다 loops배 느립니다."""
        self.eval()
        for _ in range(count):
            # 최근 context 전체를 loops번 통과시킵니다.
            logits, _ = self(ids[:, -self.config.context:])
            nxt = pick(logits[:, -1, :], temperature, top_k)  # 마지막 위치의 점수로 다음 토큰 선택
            ids = torch.cat((ids, nxt), dim=1)
        return ids
