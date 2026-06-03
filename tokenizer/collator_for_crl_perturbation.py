"""
Data collator for perturbation response prediction.
Creates padded input_ids and stacks continuous response vectors.
"""

import torch
from typing import Dict, List

import pickle
from .tokenizer import TOKEN_DICTIONARY_FILE

with open(TOKEN_DICTIONARY_FILE, "rb") as f:
    token_dictionary = pickle.load(f)

# ----------------------------
# Precollator
# ----------------------------
class PrecollatorForPerturbation:
    cls_token = "<cls>"
    cls_token_id = token_dictionary.get("<cls>")
    pad_token = "<pad>"
    pad_token_id = token_dictionary.get("<pad>")
    padding_side = "right"
    model_input_names = ["input_ids"]

    def __len__(self):
        return len(token_dictionary)


# ----------------------------
# Data Collator
# ----------------------------
class DataCollatorForCRLPerturbation:
    """
    Custom collator for perturbation response prediction.
    Pads token inputs and stacks response vectors.
    """

    def __init__(self, add_cls: bool = True, max_length: int = 2048):
        self.add_cls = add_cls
        self.max_length = max_length
        self.tokenizer = PrecollatorForPerturbation()

    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        batch_input_ids = []
        batch_attention_mask = []
        batch_response = []

        for f in features:

            # ------------------------
            # Token inputs
            # ------------------------
            input_ids = f["input_ids"]

            if self.add_cls:
                input_ids = [self.tokenizer.cls_token_id] + input_ids

            input_ids = input_ids[: self.max_length]
            attention_mask = [1] * len(input_ids)

            batch_input_ids.append(torch.tensor(input_ids, dtype=torch.long))
            batch_attention_mask.append(torch.tensor(attention_mask, dtype=torch.long))

            # ------------------------
            # Regression target
            # ------------------------
            response = torch.tensor(f["labels"], dtype=torch.float32)
            batch_response.append(response)

        # ------------------------
        # Pad sequences
        # ------------------------
        max_len = max(len(x) for x in batch_input_ids)

        padded_input_ids = torch.full(
            (len(batch_input_ids), max_len),
            self.tokenizer.pad_token_id,
            dtype=torch.long,
        )
        padded_attention_mask = torch.zeros(
            (len(batch_attention_mask), max_len),
            dtype=torch.long,
        )

        for i in range(len(batch_input_ids)):
            length = batch_input_ids[i].size(0)
            padded_input_ids[i, :length] = batch_input_ids[i]
            padded_attention_mask[i, :length] = batch_attention_mask[i]

        # ------------------------
        # Stack responses
        # ------------------------
        batch_response = torch.stack(batch_response, dim=0) 
        # shape: (B, num_genes)
        
        return {
            "input_ids": padded_input_ids,
            "attention_mask": padded_attention_mask,
            "labels": batch_response
        }
