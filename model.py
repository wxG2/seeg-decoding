"""Read-speech sEEG features to token sequences, using equal-length batches."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers.modeling_outputs import BaseModelOutput


class CNNPatchExtractor(nn.Module):
    """Encode a sequence of band features with overlapping 1D patches."""

    def __init__(self, input_dim, width):
        super().__init__()
        self.feature_cnn = nn.Sequential(
            nn.Conv1d(input_dim, 512, 3, padding=1),
            nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.1),
            nn.Conv1d(512, 256, 3, padding=1),
            nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.1),
            nn.Conv1d(256, width, 3, padding=1),
            nn.BatchNorm1d(width), nn.ReLU(),
        )
        self.patch_conv = nn.Conv1d(width, width, 4, stride=2, padding=2)

    def forward(self, eeg):
        return self.patch_conv(self.feature_cnn(eeg.transpose(1, 2))).transpose(1, 2)


class EEGEncoder(nn.Module):
    def __init__(self, input_dim, width, layers):
        super().__init__()
        self.extract = CNNPatchExtractor(input_dim, width)
        layer = nn.TransformerEncoderLayer(width, 8, 4 * width, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, layers)

    def forward(self, patches):
        width = patches.shape[-1]
        position = torch.arange(patches.shape[1], device=patches.device)[:, None]
        frequencies = torch.arange(0, width, 2, device=patches.device) / width
        angles = position * torch.exp(-math.log(10000.0) * frequencies)
        encoding = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)
        return self.transformer(patches + encoding.to(patches.dtype))


def alignment_loss(eeg, text, groups, temperature=0.07):
    """All repetitions of a sentence are positives, including off-diagonal pairs."""
    if groups.shape != (len(eeg),) or len(text) != len(eeg) or groups.unique().numel() < 2:
        raise ValueError("Supply one sentence group per pair and at least two distinct sentences.")
    logits = F.normalize(eeg, dim=-1) @ F.normalize(text, dim=-1).T / temperature
    positives = groups[:, None] == groups[None, :]
    log_probs = logits.log_softmax(1) + logits.log_softmax(0)
    return -0.5 * ((log_probs * positives).sum(1) / positives.sum(1)).mean()


class SpeechDecoder(nn.Module):
    """Two-stage model. Pass a BART conditional generation model, including its vocabulary."""

    def __init__(self, bart, input_dim=504, width=256, layers=6):
        super().__init__()
        hidden = bart.config.d_model
        self.eeg = EEGEncoder(input_dim, width, layers)
        self.mask_token = nn.Parameter(torch.zeros(width))
        self.reconstruct = nn.Sequential(
            nn.Linear(width, 2 * width), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(2 * width, width), nn.LayerNorm(width),
        )
        self.eeg_project = nn.Sequential(
            nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(0.1), nn.LayerNorm(hidden),
        )
        self.text_project = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.bart = bart.requires_grad_(False)
        self.to_bart = nn.Linear(width, hidden)
        self.decoding = False
        self.train()

    def train(self, mode=True):
        super().train(mode)
        # Freezing weights alone would leave dropout and batch statistics active.
        if self.decoding:
            self.eeg.eval()
        else:
            self.bart.eval()
        return self

    def pretrain_loss(self, eeg, input_ids, groups):
        if self.decoding:
            raise RuntimeError("The model has already switched to decoder fine-tuning.")
        patches = self.eeg.extract(eeg)
        batch, length, _ = patches.shape
        if length < 2:
            raise ValueError("Each sequence needs at least two patches.")
        indices = torch.rand(batch, length, device=eeg.device).argsort(1)
        masked = indices < max(1, int(0.15 * length))
        encoded = self.eeg(torch.where(masked[..., None], self.mask_token, patches))
        reconstruction = F.mse_loss(self.reconstruct(encoded[masked]), patches[masked].detach())

        keep = input_ids.ne(self.bart.config.pad_token_id)
        if not keep.any(dim=1).all():
            raise ValueError("Empty token sequence.")
        tokens = self.bart.get_encoder()(input_ids=input_ids, attention_mask=keep).last_hidden_state
        pooled = (tokens * keep[..., None]).sum(1) / keep.sum(1, keepdim=True)
        alignment = alignment_loss(
            self.eeg_project(encoded.mean(1)), self.text_project(pooled), groups,
        )
        return 0.8 * reconstruction + 0.2 * alignment

    def start_finetuning(self):
        """Switch once, before constructing the second optimizer."""
        self.requires_grad_(False)
        self.to_bart.requires_grad_(True)
        self.bart.model.decoder.requires_grad_(True)
        self.bart.lm_head.requires_grad_(True)
        self.decoding = True
        self.train()

    def memory(self, eeg):
        # The decoder sees the entire clean sequence, without the pretraining mask.
        patches = self.eeg.extract(eeg)
        return BaseModelOutput(last_hidden_state=self.to_bart(self.eeg(patches)))

    def forward(self, eeg, input_ids):
        if not self.decoding:
            raise RuntimeError("Call start_finetuning() before training the decoder.")
        labels = input_ids.masked_fill(input_ids.eq(self.bart.config.pad_token_id), -100)
        return self.bart(encoder_outputs=self.memory(eeg), labels=labels, use_cache=False).loss

    @torch.inference_mode()
    def generate(self, eeg, **kwargs):
        if self.training:
            raise RuntimeError("Call eval() for deterministic feature extraction.")
        return self.bart.generate(encoder_outputs=self.memory(eeg), **kwargs)
