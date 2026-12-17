"""Model A: enkoder -> z (tanh) -> kwantyzacja -> dekoder deformujący ikosferę."""
import numpy as np
import torch
from torch import nn

from common import codec
from models.decoder import IcoDecoder
from models.encoders import make_encoder


def fake_quant(z: torch.Tensor, bits: int) -> torch.Tensor:
    Q = codec.q_levels(bits)
    return z + (torch.round(z * Q) / Q - z).detach()


class AutoencoderA(nn.Module):
    def __init__(self, d=64, bits=8, level=2, encoder="dgcnn", graph_blocks=3, k=20, p_quant=0.5):
        super().__init__()
        self.d, self.bits, self.level, self.p_quant = d, bits, level, p_quant
        self.encoder = make_encoder(encoder, d, k)
        self.decoder = IcoDecoder(d, level, graph_blocks)

    def forward(self, points):
        z = self.encoder(points)
        if self.training and torch.rand(()) < self.p_quant:
            z = fake_quant(z, self.bits)
        return self.decoder(z), z

    @torch.no_grad()
    def compress(self, points) -> bytes:
        """points (1,N,6) -> bajty strumienia (nagłówek + kod)."""
        z = self.encoder(points)[0].cpu().numpy()
        return codec.encode_latent(z, self.bits, self.level, self.d)

    @torch.no_grad()
    def decompress(self, data: bytes, device=None):
        z, _, _ = codec.decode_latent(data)
        z = torch.from_numpy(z)[None].to(device or self.decoder.v0.device)
        return self.decoder(z)[0], self.decoder.faces

    def decoder_bytes(self) -> int:
        """Rozmiar wag dekodera w fp16 (do amortyzacji)."""
        return sum(p.numel() for p in self.decoder.parameters()) * 2
