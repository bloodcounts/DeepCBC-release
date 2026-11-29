# Checkpoints

Download the released weights into this folder (see the main README). Both are
licensed under CC BY-NC 4.0.

| File | Contents | SHA-256 |
|---|---|---|
| `deepcbc_encoder.pt` | pretrained DeepCBC encoder, latent dimension 256 (203 MB) | `4371a98610608da36f56c97bc29d27dc4dc43edcd7d284a9dddda469d6879d91` |
| `deepcbc_vae.pt` | full pretrained model: the same encoder plus the decoders (323 MB) | `a0d927b60092cab7f2abe73b31d2a69403614a9745172cfce0bd685a5f0932aa` |

Load them with `DeepCBCEncoder.from_checkpoint(...)` and
`DeepCBCVAE.from_checkpoint(...)`. Checkpoints written by the scripts
(fine-tuned models, pretraining runs) are not tracked in git.
