"""Optional: supervised pre-training from BEN bidding data.

This module provides utilities to bootstrap the model from existing
BEN bidding data before self-play training.
"""

import os
import logging

import torch
import torch.nn.functional as F
import numpy as np

from rlbridge.model.config import ModelConfig
from rlbridge.model.network import BridgeModel

logger = logging.getLogger(__name__)


class SupervisedTrainer:
    """Pre-train the bridge model on supervised bidding data."""

    def __init__(self, model: BridgeModel, lr: float = 1e-4,
                 device: str = 'cpu', soft_temperature: float = 0.3):
        self.model = model
        self.device = device
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.model.to(device)
        # Temperature for softmax over PIMC raw scores when computing soft KL.
        # Lower = sharper. Default 0.3 since DDS expected-tricks differ by
        # ~0.25 within a position; T=0.3 gives clear top-card preference
        # while keeping near-tied cards near-tied.
        self.soft_temperature = soft_temperature

    def _soft_kl_loss(self, card_logits: torch.Tensor,
                      raw_scores: torch.Tensor) -> torch.Tensor:
        """KL(soft_target || model) over the legal-only support.

        ``raw_scores`` is (B, 52) of mean expected tricks (zero on illegal
        positions). We treat *non-zero* positions as the legal support; the
        soft target is softmax(raw_scores / T) over those positions; the
        model prediction is softmax(card_logits) over the same positions.
        """
        # Legality: a position is legal iff its raw score was set non-zero.
        legal_mask = raw_scores != 0  # (B, 52) bool
        # Soft target over legal cards only
        scaled = raw_scores / self.soft_temperature
        scaled = scaled.masked_fill(~legal_mask, float('-inf'))
        target_log_probs = F.log_softmax(scaled, dim=-1)
        target_probs = target_log_probs.exp()
        # Model log-probs over the same legal support. card_logits should
        # already be -inf on illegal positions (PolicyHead masks), but apply
        # the same mask defensively.
        masked_logits = card_logits.masked_fill(~legal_mask, float('-inf'))
        model_log_probs = F.log_softmax(masked_logits, dim=-1)
        # KL(target || model) = sum target * (log_target - log_model)
        # Take per-example mean, then batch mean.
        kl_per_pos = target_probs * (target_log_probs - model_log_probs)
        # Replace NaN/inf at illegal positions (0 * -inf) with 0
        kl_per_pos = torch.where(legal_mask, kl_per_pos,
                                  torch.zeros_like(kl_per_pos))
        return kl_per_pos.sum(dim=-1).mean()

    @staticmethod
    def _weighted_ce(logits, targets, weights):
        """Weighted-mean CE loss. Falls back to 0 when total weight is 0."""
        per_ex = F.cross_entropy(logits, targets, reduction='none')
        wsum = weights.sum()
        if wsum.item() == 0.0:
            return torch.zeros((), device=logits.device, dtype=per_ex.dtype)
        return (per_ex * weights).sum() / wsum

    def _compute_loss_and_acc(self, bid_logits, card_logits, targets_int,
                              soft_targets, is_bid, is_soft, weights=None):
        """Shared CE+KL pathway for train and eval.

        Returns (loss_tensor, n_correct, n_examples_for_acc).
        ``n_examples_for_acc`` excludes soft (PIMC) examples, since the soft-KL
        head doesn't have a clean "correct argmax" under near-uniform tied
        targets. Accuracy is reported over hard examples only.

        ``weights`` is an optional (B,) tensor of per-example loss weights.
        With uniform weights this reduces exactly to mean CE.
        """
        bid_idx = is_bid.nonzero(as_tuple=True)[0]
        card_hard_idx = (~is_bid & ~is_soft).nonzero(as_tuple=True)[0]
        card_soft_idx = is_soft.nonzero(as_tuple=True)[0]

        if weights is None:
            weights = torch.ones(is_bid.shape[0], device=self.device)

        loss = torch.tensor(0.0, device=self.device)
        n_correct = 0
        if len(bid_idx) > 0:
            loss = loss + self._weighted_ce(
                bid_logits[bid_idx], targets_int[bid_idx], weights[bid_idx]
            )
            n_correct += (bid_logits[bid_idx].argmax(dim=-1)
                          == targets_int[bid_idx]).sum().item()
        if len(card_hard_idx) > 0:
            loss = loss + self._weighted_ce(
                card_logits[card_hard_idx], targets_int[card_hard_idx],
                weights[card_hard_idx],
            )
            n_correct += (card_logits[card_hard_idx].argmax(dim=-1)
                          == targets_int[card_hard_idx]).sum().item()
        if len(card_soft_idx) > 0:
            kl = self._soft_kl_loss(
                card_logits[card_soft_idx], soft_targets[card_soft_idx]
            )
            # Uniform weights → unchanged behaviour. With non-uniform card
            # weights, scale the KL term by the mean card weight.
            w_mean = weights[card_soft_idx].mean()
            loss = loss + kl * w_mean
        n_acc = len(bid_idx) + len(card_hard_idx)
        return loss, n_correct, n_acc

    def train_epoch(self, dataloader) -> dict:
        """Train one epoch on mixed hard-CE + soft-KL data."""
        self.model.train()
        total_loss = 0.0
        total_correct = 0
        total_acc_samples = 0
        total_loss_samples = 0

        for batch_tuple in dataloader:
            if len(batch_tuple) == 6:
                batch, targets_int, soft_targets, is_bid, is_soft, weights = batch_tuple
            else:
                batch, targets_int, soft_targets, is_bid, is_soft = batch_tuple
                weights = None
            batch = {k: v.to(self.device) for k, v in batch.items()}
            targets_int = targets_int.to(self.device)
            soft_targets = soft_targets.to(self.device)
            is_bid = is_bid.to(self.device)
            is_soft = is_soft.to(self.device)
            if weights is not None:
                weights = weights.to(self.device)

            bid_logits, card_logits, _ = self.model(batch)

            loss, n_correct, n_acc = self._compute_loss_and_acc(
                bid_logits, card_logits, targets_int, soft_targets,
                is_bid, is_soft, weights,
            )

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_loss += loss.item() * len(is_bid)
            total_loss_samples += len(is_bid)
            total_correct += n_correct
            total_acc_samples += n_acc

        return {
            'loss': total_loss / max(total_loss_samples, 1),
            'accuracy': total_correct / max(total_acc_samples, 1),
        }

    @torch.no_grad()
    def evaluate(self, dataloader) -> dict:
        """Mirror of train_epoch with no grad/optimizer step."""
        self.model.eval()
        total_loss = 0.0
        total_correct = 0
        total_acc_samples = 0
        total_loss_samples = 0

        for batch_tuple in dataloader:
            # Collate now returns a 6-tuple; tolerate legacy 5-tuples.
            if len(batch_tuple) == 6:
                batch, targets_int, soft_targets, is_bid, is_soft, weights = batch_tuple
            else:
                batch, targets_int, soft_targets, is_bid, is_soft = batch_tuple
                weights = None
            batch = {k: v.to(self.device) for k, v in batch.items()}
            targets_int = targets_int.to(self.device)
            soft_targets = soft_targets.to(self.device)
            is_bid = is_bid.to(self.device)
            is_soft = is_soft.to(self.device)
            if weights is not None:
                weights = weights.to(self.device)

            bid_logits, card_logits, _ = self.model(batch)
            loss, n_correct, n_acc = self._compute_loss_and_acc(
                bid_logits, card_logits, targets_int, soft_targets,
                is_bid, is_soft, weights,
            )

            total_loss += loss.item() * len(is_bid)
            total_loss_samples += len(is_bid)
            total_correct += n_correct
            total_acc_samples += n_acc

        self.model.train()
        return {
            'loss': total_loss / max(total_loss_samples, 1),
            'accuracy': total_correct / max(total_acc_samples, 1),
        }
