"""
Data collator for masked language modeling (MLM) adapted for single-cell transcriptomics.
Always returns masked input_ids and labels.
"""

import numpy as np
import torch

from typing import Dict, List, Optional, Union
from transformers import BatchEncoding
import pickle
from .tokenizer import TOKEN_DICTIONARY_FILE

with open(TOKEN_DICTIONARY_FILE, "rb") as f:
    token_dictionary = pickle.load(f)
    
# ----------------------------
# Precollator
# ----------------------------
class PrecollatorForMLM:
    mask_token = "<mask>"
    mask_token_id = token_dictionary.get("<mask>")
    cls_token = "<cls>"
    cls_token_id = token_dictionary.get("<cls>")
    pad_token = "<pad>"
    pad_token_id = token_dictionary.get("<pad>")
    padding_side = "right"
    model_input_names = ["input_ids"]

    def __len__(self):
        return len(token_dictionary)


# ----------------------------
# Data Collator for MLM
# ----------------------------
class DataCollatorForCRL:
    """
    Custom collator for MLM.
    Performs masking dynamically: replaces tokens with <mask> and generates labels.
    """

    def __init__(self, mask_ratio: float = 0.15, add_cls: bool = True, max_length: int = 2048):
        self.mask_ratio = mask_ratio
        self.add_cls = add_cls
        self.max_length = max_length
        self.tokenizer = PrecollatorForMLM()

    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []
        batch_cat_labels = []

        for f in features:
            input_ids = f["input_ids"]
            cat_labels = f["labels"]
            # Optionally prepend <cls>
            if self.add_cls:
                input_ids = [self.tokenizer.cls_token_id] + input_ids

            # Truncate to max_length
            input_ids = input_ids[: self.max_length]

            # Attention mask (1 for real tokens, 0 for padding)
            attention_mask = [1] * len(input_ids)

            # Convert to torch tensor
            input_ids = torch.tensor(input_ids, dtype=torch.long)

            # Create labels (copy of input_ids)
            labels = input_ids.clone()

            # Random mask
            probability_matrix = torch.full(labels.shape, self.mask_ratio)
            special_tokens_mask = labels.eq(self.tokenizer.pad_token_id) | labels.eq(self.tokenizer.cls_token_id)
            mask_indices = torch.bernoulli(probability_matrix).bool() & ~special_tokens_mask

            # Replace with mask token id
            input_ids[mask_indices] = self.tokenizer.mask_token_id

            # Labels: keep original for masked tokens, set others to -100
            labels[~mask_indices] = -100

            batch_input_ids.append(input_ids)
            batch_attention_mask.append(torch.tensor(attention_mask, dtype=torch.long))
            batch_labels.append(labels)
            batch_cat_labels.append(cat_labels)

        # Pad to max length in batch
        max_len = max(len(x) for x in batch_input_ids)
        padded_input_ids = torch.full((len(batch_input_ids), max_len), self.tokenizer.pad_token_id, dtype=torch.long)
        padded_attention_mask = torch.zeros((len(batch_attention_mask), max_len), dtype=torch.long)
        padded_labels = torch.full((len(batch_labels), max_len), -100, dtype=torch.long)

        for i in range(len(batch_input_ids)):
            length = batch_input_ids[i].size(0)
            padded_input_ids[i, :length] = batch_input_ids[i]
            padded_attention_mask[i, :length] = batch_attention_mask[i]
            padded_labels[i, :length] = batch_labels[i]

        batch_cat_labels = torch.tensor(batch_cat_labels, dtype=torch.long)
        
        
        return {
            "input_ids": padded_input_ids,
            "attention_mask": padded_attention_mask,
            "labels": padded_labels,
            "cat_labels": batch_cat_labels
        }
