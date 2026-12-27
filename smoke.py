"""Run both stages without data files, downloads or pretrained weights."""
import torch
from transformers import BartConfig, BartForConditionalGeneration

from model import SpeechDecoder


def main():
    torch.manual_seed(7)
    torch.set_num_threads(1)
    config = BartConfig(
        vocab_size=32, d_model=32, encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=4, decoder_attention_heads=4,
        encoder_ffn_dim=64, decoder_ffn_dim=64,
        pad_token_id=1, bos_token_id=0, eos_token_id=2, decoder_start_token_id=2,
    )
    model = SpeechDecoder(BartForConditionalGeneration(config), input_dim=12, width=32, layers=1)
    eeg = torch.randn(4, 12, 12)
    tokens = torch.tensor([[0, 8, 7, 2, 1], [0, 9, 4, 8, 2]] * 2)
    groups = torch.tensor([0, 1, 0, 1])

    first = torch.optim.AdamW(model.parameters(), lr=1e-4)
    pretrain = model.pretrain_loss(eeg, tokens, groups)
    pretrain.backward()
    assert torch.isfinite(pretrain) and model.mask_token.grad.norm() > 0
    assert all(p.grad is None for p in model.bart.parameters())
    first.step()
    first.zero_grad(set_to_none=True)

    model.start_finetuning()
    second = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)
    generation = model(eeg, tokens)
    generation.backward()
    assert torch.isfinite(generation) and model.to_bart.weight.grad.norm() > 0
    assert all(p.grad is None for p in model.eeg.parameters())
    assert not model.eeg.training
    second.step()
    model.eval()
    ids = model.generate(eeg, max_new_tokens=5)
    assert len(ids) == len(eeg) and ids.ndim == 2
    print("OK: pretraining, decoder update and generation on four synthetic sequences.")


if __name__ == "__main__":
    main()
