"""Complex Signal Approximation and the shared reconstruction convention."""

import torch

from .config import N_BINS, OUTPUT_WIDTH
from .model import check_batch


def masked_spectrum(
    predicted_mask: torch.Tensor, noisy_real: torch.Tensor, noisy_imag: torch.Tensor,
) -> torch.Tensor:
    """Apply the complex mask, projecting DC/Nyquist onto the real axis."""
    check_batch(predicted_mask, OUTPUT_WIDTH, "Predicted mask")
    check_batch(noisy_real, N_BINS, "Noisy real")
    check_batch(noisy_imag, N_BINS, "Noisy imaginary")
    if len(predicted_mask) != len(noisy_real) or noisy_real.shape != noisy_imag.shape:
        raise ValueError("Mask and noisy spectrum batches must align.")
    mask_real, mask_imag = predicted_mask.chunk(2, dim=-1)
    mask = torch.complex(mask_real, mask_imag)
    estimated = mask * torch.complex(noisy_real, noisy_imag)
    if not torch.isfinite(estimated).all():
        raise ValueError("Nonfinite enhanced spectrum.")
    # These two bins have no imaginary degree of freedom for a real waveform.
    imag = estimated.imag.clone()
    imag[:, (0, -1)] = 0
    return torch.complex(estimated.real, imag)


def spectrum_squared_error(
    predicted_mask: torch.Tensor, noisy_real: torch.Tensor, noisy_imag: torch.Tensor,
    clean_real: torch.Tensor, clean_imag: torch.Tensor,
) -> torch.Tensor:
    estimated = masked_spectrum(predicted_mask, noisy_real, noisy_imag)
    check_batch(clean_real, N_BINS, "Clean real")
    check_batch(clean_imag, N_BINS, "Clean imaginary")
    if estimated.shape != clean_real.shape or estimated.shape != clean_imag.shape:
        raise ValueError("Estimated and clean spectrum batches must align.")
    if torch.any(clean_imag[:, (0, -1)] != 0):
        raise ValueError("Clean DC and Nyquist coefficients must be real.")
    errors = (estimated.real - clean_real).square() + (estimated.imag - clean_imag).square()
    if not torch.isfinite(errors).all():
        raise ValueError("Nonfinite complex spectrum loss.")
    return errors


def complex_spectrum_mse(
    predicted_mask: torch.Tensor, noisy_real: torch.Tensor, noisy_imag: torch.Tensor,
    clean_real: torch.Tensor, clean_imag: torch.Tensor,
) -> torch.Tensor:
    return spectrum_squared_error(predicted_mask, noisy_real, noisy_imag, clean_real, clean_imag).mean()
