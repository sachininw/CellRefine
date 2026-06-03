import torch
import torch.nn.functional as F
from transformers import Trainer
from collections import Counter
from typing import List, Optional, Tuple, Union, Dict, Any
from torch import nn
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import numpy as np
import math 
from torch.nn import MSELoss, SmoothL1Loss

from transformers import BertPreTrainedModel, BertModel, BertForMaskedLM
from transformers.models.bert.modeling_bert import BertSelfAttention
from transformers.modeling_outputs import SequenceClassifierOutput
from transformers.modeling_outputs import SequenceClassifierOutput, MaskedLMOutput
from transformers.utils import ModelOutput, add_start_docstrings, add_start_docstrings_to_model_forward, add_code_sample_docstrings, logging
from .gmmv_latent import GMVAELatentLayer
from tokenizer import (
    DataCollatorForCRL,
    DataCollatorForCRL_Markers,
)

logger = logging.get_logger(__name__)

_CHECKPOINT_FOR_DOC = "google-bert/bert-base-uncased"
_CONFIG_FOR_DOC = "BertConfig"

# TokenClassification docstring
_CHECKPOINT_FOR_TOKEN_CLASSIFICATION = "dbmdz/bert-large-cased-finetuned-conll03-english"
_TOKEN_CLASS_EXPECTED_OUTPUT = (
    "['O', 'I-ORG', 'I-ORG', 'I-ORG', 'O', 'O', 'O', 'O', 'O', 'I-LOC', 'O', 'I-LOC', 'I-LOC'] "
)
_TOKEN_CLASS_EXPECTED_LOSS = 0.01

# SequenceClassification docstring
_CHECKPOINT_FOR_SEQUENCE_CLASSIFICATION = "textattack/bert-base-uncased-yelp-polarity"
_SEQ_CLASS_EXPECTED_OUTPUT = "'LABEL_1'"
_SEQ_CLASS_EXPECTED_LOSS = 0.01

def create_bert_self_attention_mask(batch_size, seq_length):
    # Start with all zeros
    attention_mask = torch.zeros(batch_size, seq_length, seq_length)
    
    # Allow the first token to attend to all tokens
    attention_mask[:, 0, :] = 1  # First token attends to all
    
    # Allow other tokens to only attend to themselves
    for i in range(1, seq_length):
        attention_mask[:, i, i] = 1  # Other tokens attend only to themselves
    
    return attention_mask

class ContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.1, eps=1e-6):
        super().__init__()
        self.temperature = temperature
        self.eps = eps
    
    def forward(self, emb, labels):
        # Validate inputs
        assert not torch.isnan(emb).any(), "NaN in embeddings"
        assert not torch.isinf(emb).any(), "Inf in embeddings"

        # Normalize embeddings
        emb = nn.functional.normalize(emb, dim=1)

        # Compute similarity matrix
        sim_matrix = torch.matmul(emb, emb.T) / self.temperature
        
        # Labels and mask
        labels = labels.view(-1, 1)
        mask = torch.eq(labels, labels.T).float()
        mask.fill_diagonal_(0)

        # Numerical stability with logsumexp
        log_prob = sim_matrix - torch.logsumexp(sim_matrix, dim=1, keepdim=True)
        
        # Validate logsumexp output
        assert not torch.isnan(log_prob).any(), "NaN in log_prob"
        assert not torch.isinf(log_prob).any(), "Inf in log_prob"

        # Handle edge case with no positive pairs
        #if mask.sum() == 0:
        #    return 0 
        
        # Compute mean log probability for positive samples
        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + self.eps)

        # Compute loss
        loss = -mean_log_prob_pos.mean()

        return loss


class AdditiveAngularMarginLoss(nn.Module):
    """ 
        Insightface implementation : https://github.com/deepinsight/insightface/blob/master/recognition/arcface_torch/losses.py
        ArcFace (https://arxiv.org/pdf/1801.07698v1.pdf):
    """
    def __init__(self, s=64.0, margin=0.5):
        super(AdditiveAngularMarginLoss, self).__init__()
        self.s = s
        self.margin = margin
        
        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.theta = math.cos(math.pi - margin)
        self.sinmm = math.sin(math.pi - margin) * margin
        self.easy_margin = False

    def forward(self, cos: torch.Tensor, labels: torch.Tensor):
        # cos is in [-1,1], shape [B, C]
        cos = torch.clamp(cos, -1.0 + 1e-7, 1.0 - 1e-7)
        sin = torch.sqrt(torch.clamp(1.0 - cos * cos, min=1e-7))
        phi = cos * self.cos_m - sin * self.sin_m  # cos(theta + m)

        one_hot = F.one_hot(labels.clamp_min(0), num_classes=cos.size(1)).float()  # assume labels >=0
        # if you need to support ignore_index=-1 in CE, don't set one_hot for those; CE will ignore later

        out = one_hot * phi + (1.0 - one_hot) * cos
        return out * self.s

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2, reduction="mean"):
        """
        Numerically stable Focal Loss with same output structure as nn.CrossEntropyLoss.
        Args:
            alpha (dict or tensor, optional): Class weights.
            gamma (float): Focusing parameter.
            reduction (str): 'mean', 'sum', or 'none'.
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        """
        Args:
            inputs: Logits of shape (batch_size, num_classes).
            targets: Ground-truth labels of shape (batch_size).
        """
        # Log-softmax for stability
        log_probs = F.log_softmax(inputs, dim=1)
        probs = torch.exp(log_probs)

        # Gather true-class probabilities
        logpt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)

        # Compute focal loss (no CE call here, fully stable)
        focal_loss = -((1 - pt) ** self.gamma) * logpt

        # Apply alpha weights if provided
        if self.alpha is not None:
            if isinstance(self.alpha, dict):
                alpha_tensor = torch.tensor(
                    [self.alpha[t.item()] for t in targets],
                    device=inputs.device,
                    dtype=inputs.dtype
                )
            else:  # assume tensor
                alpha_tensor = self.alpha[targets]
            focal_loss = focal_loss * alpha_tensor

        # Reduction (same as CrossEntropyLoss)
        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss
            

def compute_alpha_from_dataset(dataset):
    """
    Compute alpha weights dynamically from the dataset.
    Args:
        dataset: Dataset provided to Transformers Trainer (expects 'labels' as a key).
    Returns:
        alpha (dict): Class weights normalized to sum to 1.
    """
    

    # Extract all labels from the dataset
    labels = []
    for example in dataset:
        labels.append(example["labels"])

    # Count occurrences of each class
    label_counts = Counter(labels)

    # Compute inverse class weights
    alpha = {class_id: 1.0 / count for class_id, count in label_counts.items()}

    # Normalize weights
    alpha = {class_id: weight / sum(alpha.values()) for class_id, weight in alpha.items()}
    return alpha


class MarkersTrainer(Trainer):
    def __init__(self, *args, alpha_dataset=None, gamma=2, **kwargs):
        super().__init__(*args, **kwargs)

        alpha = compute_alpha_from_dataset(alpha_dataset)
        self.focal_loss = FocalLoss(alpha=alpha, gamma=gamma)
        self.contrastive_loss = ContrastiveLoss()

    def compute_loss(self, model, inputs, num_items_in_batch=False, return_outputs=False):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        latent_rep = outputs.hidden_states

        ce_loss = self.focal_loss(logits, labels)
        contr_loss = self.contrastive_loss(latent_rep, labels)

        loss = ce_loss + contr_loss

        return (loss, outputs) if return_outputs else loss


class CustomTrainer(Trainer):
    def __init__(self, *args, alpha_dataset=None, gamma=2, **kwargs):
        super().__init__(*args, **kwargs)

        # Dynamically compute alpha from the dataset
        alpha = compute_alpha_from_dataset(alpha_dataset)

        # Initialize focal loss with dynamic alpha
        self.focal_loss = FocalLoss(alpha=alpha, gamma=gamma)
        self.contrastive_loss = ContrastiveLoss()
        self.marker_cell_matching = nn.BCEWithLogitsLoss()
        

    def compute_loss(self, model, inputs, num_items_in_batch=False, return_outputs=False):
        """
        Custom loss computation with focal loss.
        """
        labels = inputs.pop("labels")

        outputs = model(**inputs)
        
        logits = outputs.logits
        gauss_loss= outputs.loss

        ce_loss = self.focal_loss(logits, labels)
        #contr_loss = self.contrastive_loss(emb, labels)

        '''
        contr_markers_cells_embed = torch.cat((emb, markers_embed), dim=0)  
        contr_markers_cells_labels = torch.cat((labels, marker_labels), dim=0)  
        contr_loss_cell_marker = self.contrastive_loss(contr_markers_cells_embed, contr_markers_cells_labels)
        contr_loss_marker_marker = self.contrastive_loss(markers_embed,marker_labels)
        '''
    
        #loss = 0.2*ce_loss + 0.2*contr_loss + 0.2* match_loss + 0.2* contr_loss_cell_marker + 0.2*contr_loss_marker_marker
        loss = ce_loss 
        #loss = ce_loss

        '''
        similarity_scores = np.array(similarity_scores)
        comparison_matrix = np.array(comparison_matrix)
        similarity_scores = ((similarity_scores >= 0.5).astype(int))

        print(np.mean(similarity_scores==comparison_matrix))

        similarity_scores_flat = similarity_scores.flatten()
        comparison_matrix_flat = comparison_matrix.flatten()

        print(f1_score(similarity_scores_flat, comparison_matrix_flat, average='macro'))
        '''
    
        return (loss, outputs) if return_outputs else loss


    '''
    def training_step(
        self, model: nn.Module, inputs: Dict[str, Union[torch.Tensor, Any]], num_items_in_batch=None
    ) -> torch.Tensor:
        """
        Perform a training step on a batch of inputs.

        Subclass and override to inject custom behavior.

        Args:
            model (`nn.Module`):
                The model to train.
            inputs (`Dict[str, Union[torch.Tensor, Any]]`):
                The inputs and targets of the model.

                The dictionary will be unpacked before being fed to the model. Most models expect the targets under the
                argument `labels`. Check your model's documentation for all accepted arguments.

        Return:
            `torch.Tensor`: The tensor with training loss on this batch.
        """


        model.train()
        if hasattr(self.optimizer, "train") and callable(self.optimizer.train):
            self.optimizer.train()

        inputs = self._prepare_inputs(inputs)

        labels = inputs.get("labels")
        label_set = set(labels.tolist())

        if not len(label_set) < len(labels):
            return None

        if is_sagemaker_mp_enabled():
            loss_mb = smp_forward_backward(model, inputs, self.args.gradient_accumulation_steps)
            return loss_mb.reduce_mean().detach().to(self.args.device)

        with self.compute_loss_context_manager():
            loss = self.compute_loss(model, inputs, num_items_in_batch=num_items_in_batch)

        del inputs
        if (
            self.args.torch_empty_cache_steps is not None
            and self.state.global_step % self.args.torch_empty_cache_steps == 0
        ):
            if is_torch_xpu_available():
                torch.xpu.empty_cache()
            elif is_torch_mlu_available():
                torch.mlu.empty_cache()
            elif is_torch_musa_available():
                torch.musa.empty_cache()
            elif is_torch_npu_available():
                torch.npu.empty_cache()
            elif is_torch_mps_available(min_version="2.0"):
                torch.mps.empty_cache()
            else:
                torch.cuda.empty_cache()

        kwargs = {}

        # For LOMO optimizers you need to explicitly use the learnign rate
        if self.args.optim in [OptimizerNames.LOMO, OptimizerNames.ADALOMO]:
            kwargs["learning_rate"] = self._get_learning_rate()

        if self.args.n_gpu > 1:
            loss = loss.mean()  # mean() to average on multi-gpu parallel training

        if self.use_apex:
            with amp.scale_loss(loss, self.optimizer) as scaled_loss:
                scaled_loss.backward()
        else:
            # Finally we need to normalize the loss for reporting
            if num_items_in_batch is None:
                loss = loss / self.args.gradient_accumulation_steps

            self.accelerator.backward(loss, **kwargs)

            return loss.detach()
    
    '''
    

'''

class CustomTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.focal_loss = FocalLoss(alpha=1, gamma=2)

    def compute_loss(self, model, inputs, num_items_in_batch=False, return_outputs=False):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss = self.focal_loss(logits, labels)
        return (loss, outputs) if return_outputs else loss
'''

BERT_START_DOCSTRING = r"""

    This model inherits from [`PreTrainedModel`]. Check the superclass documentation for the generic methods the
    library implements for all its model (such as downloading or saving, resizing the input embeddings, pruning heads
    etc.)

    This model is also a PyTorch [torch.nn.Module](https://pytorch.org/docs/stable/nn.html#torch.nn.Module) subclass.
    Use it as a regular PyTorch Module and refer to the PyTorch documentation for all matter related to general usage
    and behavior.

    Parameters:
        config ([`BertConfig`]): Model configuration class with all the parameters of the model.
            Initializing with a config file does not load the weights associated with the model, only the
            configuration. Check out the [`~PreTrainedModel.from_pretrained`] method to load the model weights.
"""

BERT_INPUTS_DOCSTRING = r"""
    Args:
        input_ids (`torch.LongTensor` of shape `({0})`):
            Indices of input sequence tokens in the vocabulary.

            Indices can be obtained using [`AutoTokenizer`]. See [`PreTrainedTokenizer.encode`] and
            [`PreTrainedTokenizer.__call__`] for details.

            [What are input IDs?](../glossary#input-ids)
        attention_mask (`torch.FloatTensor` of shape `({0})`or `(batch_size, sequence_length, target_length)`, *optional*):
            Mask to avoid performing attention on padding token indices. Mask values selected in `[0, 1]`:

            - 1 for tokens that are **not masked**,
            - 0 for tokens that are **masked**.

            [What are attention masks?](../glossary#attention-mask)
        token_type_ids (`torch.LongTensor` of shape `({0})`, *optional*):
            Segment token indices to indicate first and second portions of the inputs. Indices are selected in `[0,
            1]`:

            - 0 corresponds to a *sentence A* token,
            - 1 corresponds to a *sentence B* token.

            [What are token type IDs?](../glossary#token-type-ids)
        position_ids (`torch.LongTensor` of shape `({0})`, *optional*):
            Indices of positions of each input sequence tokens in the position embeddings. Selected in the range `[0,
            config.max_position_embeddings - 1]`.

            [What are position IDs?](../glossary#position-ids)
        head_mask (`torch.FloatTensor` of shape `(num_heads,)` or `(num_layers, num_heads)`, *optional*):
            Mask to nullify selected heads of the self-attention modules. Mask values selected in `[0, 1]`:

            - 1 indicates the head is **not masked**,
            - 0 indicates the head is **masked**.

        inputs_embeds (`torch.FloatTensor` of shape `({0}, hidden_size)`, *optional*):
            Optionally, instead of passing `input_ids` you can choose to directly pass an embedded representation. This
            is useful if you want more control over how to convert `input_ids` indices into associated vectors than the
            model's internal embedding lookup matrix.
        output_attentions (`bool`, *optional*):
            Whether or not to return the attentions tensors of all attention layers. See `attentions` under returned
            tensors for more detail.
        output_hidden_states (`bool`, *optional*):
            Whether or not to return the hidden states of all layers. See `hidden_states` under returned tensors for
            more detail.
        return_dict (`bool`, *optional*):
            Whether or not to return a [`~utils.ModelOutput`] instead of a plain tuple.
"""

@add_start_docstrings(
    """
    Bert Model transformer with a sequence classification/regression head on top (a linear layer on top of the pooled
    output) e.g. for GLUE tasks.
    """,
    BERT_START_DOCSTRING,
)


class CRLForSequenceClassification(BertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.config = config

        self.bert = BertModel(config)
        #self.bert_self_attn = BertSelfAttention(config)
        
        classifier_dropout = (
            config.classifier_dropout if config.classifier_dropout is not None else config.hidden_dropout_prob
        )
        self.dropout = nn.Dropout(classifier_dropout)
        self.gmm_latent = GMVAELatentLayer(config.hidden_size, config.hidden_size, config.num_labels)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.angular = AdditiveAngularMarginLoss()

        # Initialize weights and apply final processing
        self.post_init()

    @add_start_docstrings_to_model_forward(BERT_INPUTS_DOCSTRING.format("batch_size, sequence_length"))
    @add_code_sample_docstrings(
        checkpoint=_CHECKPOINT_FOR_SEQUENCE_CLASSIFICATION,
        output_type=SequenceClassifierOutput,
        config_class=_CONFIG_FOR_DOC,
        expected_output=_SEQ_CLASS_EXPECTED_OUTPUT,
        expected_loss=_SEQ_CLASS_EXPECTED_LOSS,
    )

   
    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple[torch.Tensor], SequenceClassifierOutput]:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size,)`, *optional*):
            Labels for computing the sequence classification/regression loss. Indices should be in `[0, ...,
            config.num_labels - 1]`. If `config.num_labels == 1` a regression loss is computed (Mean-Square loss), If
            `config.num_labels > 1` a classification loss is computed (Cross-Entropy).
        """
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        
        outputs = self.bert(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        pooled_output = outputs[1]
        h_cell = self.dropout(pooled_output)
       
        out, gauss_loss = self.gmm_latent(h_cell)

        emb = out

        assert not torch.isnan(emb).any(), "NaN in embeddings"
        logits = self.classifier(emb)
        #logits = self.angular(logits, labels)

        loss = None

        if labels is not None:
            if self.config.problem_type is None:
                if self.num_labels == 1:
                    self.config.problem_type = "regression"
                elif self.num_labels > 1 and (labels.dtype == torch.long or labels.dtype == torch.int):
                    self.config.problem_type = "single_label_classification"
                else:
                    self.config.problem_type = "multi_label_classification"

            if self.config.problem_type == "regression":
                loss_fct = MSELoss()
                if self.num_labels == 1:
                    loss = loss_fct(logits.squeeze(), labels.squeeze())
                else:
                    loss = loss_fct(logits, labels)
            elif self.config.problem_type == "single_label_classification":
                loss_fct = CrossEntropyLoss()
                loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
            elif self.config.problem_type == "multi_label_classification":
                loss_fct = BCEWithLogitsLoss()
                loss = loss_fct(logits, labels)
        if not return_dict:
            output = (logits,) + outputs[2:]
            return ((loss,) + output) if loss is not None else output

        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=[outputs,emb],
            attentions=outputs.attentions
        )

class CRLForSequenceClassification_No_GMM(BertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.config = config

        self.bert = BertModel(config)
        #self.bert_self_attn = BertSelfAttention(config)
        
        classifier_dropout = (
            config.classifier_dropout if config.classifier_dropout is not None else config.hidden_dropout_prob
        )
        self.dropout = nn.Dropout(classifier_dropout)
        self.gmm_latent = GMVAELatentLayer(config.hidden_size, config.hidden_size, config.num_labels)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.angular = AdditiveAngularMarginLoss()

        # Initialize weights and apply final processing
        self.post_init()

    @add_start_docstrings_to_model_forward(BERT_INPUTS_DOCSTRING.format("batch_size, sequence_length"))
    @add_code_sample_docstrings(
        checkpoint=_CHECKPOINT_FOR_SEQUENCE_CLASSIFICATION,
        output_type=SequenceClassifierOutput,
        config_class=_CONFIG_FOR_DOC,
        expected_output=_SEQ_CLASS_EXPECTED_OUTPUT,
        expected_loss=_SEQ_CLASS_EXPECTED_LOSS,
    )

   
    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple[torch.Tensor], SequenceClassifierOutput]:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size,)`, *optional*):
            Labels for computing the sequence classification/regression loss. Indices should be in `[0, ...,
            config.num_labels - 1]`. If `config.num_labels == 1` a regression loss is computed (Mean-Square loss), If
            `config.num_labels > 1` a classification loss is computed (Cross-Entropy).
        """
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        
        outputs = self.bert(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        pooled_output = outputs[1]
        h_cell = self.dropout(pooled_output)
       
        out = h_cell

        emb = out

        assert not torch.isnan(emb).any(), "NaN in embeddings"
        logits = self.classifier(emb)
        #logits = self.angular(logits, labels)

        loss = None

        if labels is not None:
            if self.config.problem_type is None:
                if self.num_labels == 1:
                    self.config.problem_type = "regression"
                elif self.num_labels > 1 and (labels.dtype == torch.long or labels.dtype == torch.int):
                    self.config.problem_type = "single_label_classification"
                else:
                    self.config.problem_type = "multi_label_classification"

            if self.config.problem_type == "regression":
                loss_fct = MSELoss()
                if self.num_labels == 1:
                    loss = loss_fct(logits.squeeze(), labels.squeeze())
                else:
                    loss = loss_fct(logits, labels)
            elif self.config.problem_type == "single_label_classification":
                loss_fct = CrossEntropyLoss()
                loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
            elif self.config.problem_type == "multi_label_classification":
                loss_fct = BCEWithLogitsLoss()
                loss = loss_fct(logits, labels)
        if not return_dict:
            output = (logits,) + outputs[2:]
            return ((loss,) + output) if loss is not None else output

        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=[outputs,emb],
            attentions=outputs.attentions
        )

class GFForMaskedImputation(BertForMaskedLM):
    def __init__(self, config):
        super().__init__(config)
        
        # BertForMaskedLM already includes:
        # - self.bert (BertModel)
        # - self.cls (BertOnlyMLMHead) for predictions
        
        # Additional components matching your architecture
        classifier_dropout = (
            config.classifier_dropout if config.classifier_dropout is not None else config.hidden_dropout_prob
        )
        self.dropout = nn.Dropout(classifier_dropout)
        
        # Mask token id (usually 103 for BERT)
        self.mask_token_id = config.mask_token_id if hasattr(config, 'mask_token_id') else 10000
        
        # Initialize weights
        self.post_init()
    
    
    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        mask_ratio: float = 0.05,
        labels: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        
        # Create masked input and labels if not provided
        if labels is None:
            masked_input_ids, mask_indices, labels = self.create_masked_input(input_ids, mask_ratio)
        else:
            masked_input_ids = input_ids
            mask_indices = (labels != -100)
        
        # Store original values at masked positions
        original_masked_values = labels[mask_indices]
        
        # Get BERT outputs for masked sequence
        outputs = self.bert(
            masked_input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        
        # Use pooled output for GMM latent (matching your classification model)
        sequence_output = outputs.last_hidden_state
        pooler_output = outputs.last_hidden_state[:, 0, :]
        
        gauss_loss = 0
        
        assert not torch.isnan(sequence_output).any(), "NaN in embeddings"

        # Step 4: MLM head → logits
        prediction_scores = self.cls(sequence_output)            # [batch, seq_len, vocab]

        # Step 5: Loss on masked positions
        masked_lm_loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            masked_lm_loss = loss_fct(
                prediction_scores.view(-1, self.config.vocab_size),
                labels.view(-1)
            )

        if not return_dict:
            output = (prediction_scores,) + outputs[2:]
            return ((masked_lm_loss,) + output) if masked_lm_loss is not None else output

        return {
            "loss": masked_lm_loss,
            "logits": prediction_scores,
            "masked_predictions": prediction_scores[mask_indices] if mask_indices is not None else None,
            "original_masked_values": original_masked_values,
            "mask_indices": mask_indices,
            "cellemb": pooler_output,
            "attentions": outputs.attentions,
            "gauss_loss": gauss_loss,
            "sequence_output": sequence_output,
        }


class SCRLForMaskedImputation(BertForMaskedLM):
    def __init__(self, config):
        super().__init__(config)
        
        # BertForMaskedLM already includes:
        # - self.bert (BertModel)
        # - self.cls (BertOnlyMLMHead) for predictions
        
        # Additional components matching your architecture
        classifier_dropout = (
            config.classifier_dropout if config.classifier_dropout is not None else config.hidden_dropout_prob
        )
        self.dropout = nn.Dropout(classifier_dropout)
        
        # GMM latent layer - using vocab_size instead of num_labels for imputation

        self.gmm_latent = GMVAELatentLayer(config.hidden_size, config.hidden_size, config.num_labels)
        
        # Mask token id (usually 103 for BERT)
        self.mask_token_id = config.mask_token_id if hasattr(config, 'mask_token_id') else 10000
        
        # Initialize weights
        self.post_init()
    
    
    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        mask_ratio: float = 0.05,
        labels: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        
        # Create masked input and labels if not provided
        if labels is None:
            masked_input_ids, mask_indices, labels = self.create_masked_input(input_ids, mask_ratio)
        else:
            masked_input_ids = input_ids
            mask_indices = (labels != -100)
        
        # Store original values at masked positions
        original_masked_values = labels[mask_indices]
        
        # Get BERT outputs for masked sequence
        outputs = self.bert(
            masked_input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        
        # Use pooled output for GMM latent (matching your classification model)
        sequence_output = outputs.last_hidden_state
        pooler_output = outputs.last_hidden_state[:, 0, :]
        
        pooler_output, gauss_loss = self.gmm_latent(pooler_output)
        #gauss_loss = 0
        
        assert not torch.isnan(sequence_output).any(), "NaN in embeddings"

        # Step 4: MLM head → logits
        prediction_scores = self.cls(sequence_output)            # [batch, seq_len, vocab]

        # Step 5: Loss on masked positions
        masked_lm_loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            masked_lm_loss = loss_fct(
                prediction_scores.view(-1, self.config.vocab_size),
                labels.view(-1)
            )

        if not return_dict:
            output = (prediction_scores,) + outputs[2:]
            return ((masked_lm_loss,) + output) if masked_lm_loss is not None else output

        return {
            "loss": masked_lm_loss,
            "logits": prediction_scores,
            "masked_predictions": prediction_scores[mask_indices] if mask_indices is not None else None,
            "original_masked_values": original_masked_values,
            "mask_indices": mask_indices,
            "cellemb": pooler_output,
            "attentions": outputs.attentions,
            "gauss_loss": gauss_loss,
            "sequence_output": sequence_output,
        }


class SCRLForMaskedImputation_No_GMM(BertForMaskedLM):
    def __init__(self, config):
        super().__init__(config)
        
        # BertForMaskedLM already includes:
        # - self.bert (BertModel)
        # - self.cls (BertOnlyMLMHead) for predictions
        
        # Additional components matching your architecture
        classifier_dropout = (
            config.classifier_dropout if config.classifier_dropout is not None else config.hidden_dropout_prob
        )
        self.dropout = nn.Dropout(classifier_dropout)
        
        # GMM latent layer - using vocab_size instead of num_labels for imputation
        self.gmm_latent = GMVAELatentLayer(config.hidden_size, config.hidden_size, config.num_labels)
        
        # Mask token id (usually 103 for BERT)
        self.mask_token_id = config.mask_token_id if hasattr(config, 'mask_token_id') else 10000
        
        # Initialize weights
        self.post_init()
    
    
    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        mask_ratio: float = 0.05,
        labels: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        
        # Create masked input and labels if not provided
        if labels is None:
            masked_input_ids, mask_indices, labels = self.create_masked_input(input_ids, mask_ratio)
        else:
            masked_input_ids = input_ids
            mask_indices = (labels != -100)
        
        # Store original values at masked positions
        original_masked_values = labels[mask_indices]
        
        # Get BERT outputs for masked sequence
        outputs = self.bert(
            masked_input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        
        # Use pooled output for GMM latent (matching your classification model)
        sequence_output = outputs.last_hidden_state
        pooler_output = outputs.last_hidden_state[:, 0, :]
        
        gauss_loss = 0
        
        assert not torch.isnan(sequence_output).any(), "NaN in embeddings"

        # Step 4: MLM head → logits
        prediction_scores = self.cls(sequence_output)            # [batch, seq_len, vocab]

        # Step 5: Loss on masked positions
        masked_lm_loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            masked_lm_loss = loss_fct(
                prediction_scores.view(-1, self.config.vocab_size),
                labels.view(-1)
            )

        if not return_dict:
            output = (prediction_scores,) + outputs[2:]
            return ((masked_lm_loss,) + output) if masked_lm_loss is not None else output

        return {
            "loss": masked_lm_loss,
            "logits": prediction_scores,
            "masked_predictions": prediction_scores[mask_indices] if mask_indices is not None else None,
            "original_masked_values": original_masked_values,
            "mask_indices": mask_indices,
            "cellemb": pooler_output,
            "attentions": outputs.attentions,
            "gauss_loss": gauss_loss,
            "sequence_output": sequence_output,
        }
        

class CRLMARKERSForSequenceClassification(BertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.config = config

        self.bert = BertModel(config)
        
        classifier_dropout = (
            config.classifier_dropout if config.classifier_dropout is not None else config.hidden_dropout_prob
        )
        self.dropout = nn.Dropout(classifier_dropout)

        self.classifier = nn.Linear(config.hidden_size, config.num_labels)

        # Initialize weights and apply final processing
        self.post_init()

    @add_start_docstrings_to_model_forward(BERT_INPUTS_DOCSTRING.format("batch_size, sequence_length"))
    @add_code_sample_docstrings(
        checkpoint=_CHECKPOINT_FOR_SEQUENCE_CLASSIFICATION,
        output_type=SequenceClassifierOutput,
        config_class=_CONFIG_FOR_DOC,
        expected_output=_SEQ_CLASS_EXPECTED_OUTPUT,
        expected_loss=_SEQ_CLASS_EXPECTED_LOSS,
    )

   
    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple[torch.Tensor], SequenceClassifierOutput]:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size,)`, *optional*):
            Labels for computing the sequence classification/regression loss. Indices should be in `[0, ...,
            config.num_labels - 1]`. If `config.num_labels == 1` a regression loss is computed (Mean-Square loss), If
            `config.num_labels > 1` a classification loss is computed (Cross-Entropy).
        """
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        
        outputs = self.bert(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        pooled_output = outputs[1]

        pooled_output = self.dropout(pooled_output)

        assert not torch.isnan(pooled_output).any(), "NaN in embeddings"
        logits = self.classifier(pooled_output)

        loss = None

        if labels is not None:
            if self.config.problem_type is None:
                if self.num_labels == 1:
                    self.config.problem_type = "regression"
                elif self.num_labels > 1 and (labels.dtype == torch.long or labels.dtype == torch.int):
                    self.config.problem_type = "single_label_classification"
                else:
                    self.config.problem_type = "multi_label_classification"

            if self.config.problem_type == "regression":
                loss_fct = MSELoss()
                if self.num_labels == 1:
                    loss = loss_fct(logits.squeeze(), labels.squeeze())
                else:
                    loss = loss_fct(logits, labels)
            elif self.config.problem_type == "single_label_classification":
                loss_fct = CrossEntropyLoss()
                loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
            elif self.config.problem_type == "multi_label_classification":
                loss_fct = BCEWithLogitsLoss()
                loss = loss_fct(logits, labels)
        if not return_dict:
            output = (logits,) + outputs[2:]
            return ((loss,) + output) if loss is not None else output

        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=pooled_output,
            attentions=outputs.attentions
        )

class CRLForPerturbationResponse(BertPreTrainedModel):
    """
    Predicts post-perturbation gene expression (or delta expression)
    from a pre-perturbation cell gene-expression sequence.
    """

    def __init__(self, config):
        super().__init__(config)
        self.config = config

        # ------------------
        # Backbone
        # ------------------
        self.bert = BertModel(config)

        classifier_dropout = (
            config.classifier_dropout
            if config.classifier_dropout is not None
            else config.hidden_dropout_prob
        )
        self.dropout = nn.Dropout(classifier_dropout)

        # ------------------
        # Latent modeling (same as your CRL)
        # ------------------
        self.gmm_latent = GMVAELatentLayer(
            config.hidden_size,
            config.hidden_size,
            config.num_labels  # typically cell types or latent components
        )

        # ------------------
        # Response head
        # ------------------
        assert hasattr(config, "response_dim"), \
            "config.response_dim must be set (number of genes to predict)"

        self.response_head = nn.Linear(
            config.hidden_size,
            config.response_dim
        )

        nn.init.zeros_(self.response_head.weight)
        nn.init.zeros_(self.response_head.bias)
        
        # ------------------
        # Loss configuration
        # ------------------
        self.use_smooth_l1 = getattr(config, "use_smooth_l1", False)

        self.post_init()

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,

        # 🔑 regression target
        labels: Optional[torch.Tensor] = None,

        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, SequenceClassifierOutput]:

        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        # ------------------
        # Encode cell
        # ------------------
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        pooled_output = outputs[1]  # [CLS]
        h_cell = self.dropout(pooled_output)

        # ------------------
        # Latent embedding
        # ------------------
        z_cell, gmm_loss = self.gmm_latent(h_cell)
        assert not torch.isnan(z_cell).any(), "NaN in latent embedding"

        # ------------------
        # Predict response
        # ------------------
        pred_response = self.response_head(z_cell)
        # shape: (batch_size, response_dim)

        # ------------------
        # Loss
        # ------------------
        loss = None
        if labels is not None:
            if self.use_smooth_l1:
                loss_fct = SmoothL1Loss()  # robust to outliers
            else:
                loss_fct = MSELoss()

            recon_loss = loss_fct(pred_response, labels)

            # Optional: weight latent regularization
            loss = recon_loss

        if not return_dict:
            output = (pred_response, z_cell)
            return ((loss,) + output) if loss is not None else output

        return SequenceClassifierOutput(
            loss=loss,
            logits=pred_response,  # HF expects "logits"
        )

class GF(nn.Module):
    def __init__(
        self, 
        cell_encoder,
        
    ):
        super().__init__()
        self.cell_encoder = cell_encoder
        

    def forward(self, input_ids=None, attention_mask=None, labels=None, cat_labels=None, **kwargs):

        cell = self.cell_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels = labels
        )
        sequence_output = cell["sequence_output"]
        cell_embs = cell["cellemb"]
        masked_logits = cell["logits"][cell["mask_indices"]]   # [N_masked, vocab]
        masked_targets = cell["original_masked_values"].long()

        mlm_loss = cell["loss"]


        total_loss = mlm_loss
        
        print('total_loss:', total_loss)

        if not self.training:
            pred_probs = F.softmax(masked_logits / 0.07, dim=-1)
            embedding_layer = self.cell_encoder.bert.embeddings.word_embeddings
            
            # True embeddings
            true_embeddings = embedding_layer(masked_targets)  # [N_mask, D]

            # All token embeddings
            all_embeddings = embedding_layer.weight  # [V, D]

            # Predicted embedding = probability-weighted sum
            pred_embeddings = pred_probs @ all_embeddings  # [N_mask, D]
            dummy_logits = torch.zeros(
                (cell_embs.size(0), 1),
                device=cell_embs.device,
                dtype=cell_embs.dtype
            )
            return {
                "loss": total_loss,
                "logits": dummy_logits, 
                "true_embeddings": true_embeddings,
                "pred_embeddings": pred_embeddings,
            }

        # During training → only return loss
        
        return {"loss": total_loss}

class SCRLEvolve(nn.Module):
    def __init__(
        self, 
        cell_encoder,
        marker_encoder,
        marker_dataset,
        hard_classes=None,
        margin = 0.1,
        temp = 0.07
    ):
        super().__init__()
        self.cell_encoder = cell_encoder
        self.marker_encoder = marker_encoder
        self.marker_dataset = marker_dataset
        self.margin = margin
        self.hard_classes = hard_classes
        self.temp = temp

        self.sim_ce_loss = nn.CrossEntropyLoss()

        for p in self.marker_encoder.parameters():
            p.requires_grad = True
        

    # --------Marker Pooling --------
    def _get_cls_embedding(self, hidden_state, pooler_output=None):
        if hidden_state is not None and hidden_state.dim() == 3:
            return hidden_state[:, 0, :]
        elif pooler_output is not None:
            return pooler_output
        elif hidden_state is not None and hidden_state.dim() == 2:
            return hidden_state
        else:
            raise ValueError("Unexpected hidden state shape")
    
    def compute_hard_pair_loss(self, cell_embs, labels, hard_classes, margin = 0.1):
        pairs = []
        B = labels.size(0)

        for i in range(B):
            li = labels[i].item()
            if li not in hard_classes:
                continue

            hard_set = set(hard_classes[li])

            for j in range(B):
                if i == j:
                    continue
                if labels[j].item() in hard_set:
                    pairs.append((i, j))

        if len(pairs) == 0:
            return torch.tensor(0.0, device=cell_embs.device)

        i_idx = torch.tensor([i for i, _ in pairs], device=cell_embs.device)
        j_idx = torch.tensor([j for _, j in pairs], device=cell_embs.device)

        emb_i = cell_embs[i_idx]
        emb_j = cell_embs[j_idx]

        emb_i = F.normalize(emb_i, p=2, dim=1)
        emb_j = F.normalize(emb_j, p=2, dim=1)

        # push apart
        loss = torch.clamp(F.cosine_similarity(emb_i, emb_j) - margin, min=0).mean()
        return loss


    # -------- Marker embeddings --------
    def compute_all_marker_embs(self):
        loader = DataLoader(
            self.marker_dataset,
            batch_size=64,
            shuffle=False,
            collate_fn=DataCollatorForCRL_Markers(),
        )
        all_embs = []
        for d in loader:
            out = self.marker_encoder(
                input_ids=d["input_ids"].to(self.marker_encoder.device),
                attention_mask=d["attention_mask"].to(self.marker_encoder.device),
            )
            marker_emb = self._get_cls_embedding(out.last_hidden_state, out.pooler_output)
            all_embs.append(marker_emb)
        return torch.cat(all_embs, dim=0)  # [C, D]


    # =========================================================
    #                     FORWARD PASS
    # =========================================================
    def forward(self, input_ids=None, attention_mask=None, labels=None, cat_labels=None, **kwargs):

        cell = self.cell_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels = labels
        )
        sequence_output = cell["sequence_output"]
        cell_embs = cell["cellemb"]
        masked_logits = cell["logits"][cell["mask_indices"]]   # [N_masked, vocab]
        masked_targets = cell["original_masked_values"].long()

        mlm_loss = cell["loss"]
        gauss_loss = cell['gauss_loss']

        marker_embs = self.compute_all_marker_embs()
        cell_norm = F.normalize(cell_embs, p=2, dim=1)
        marker_norm = F.normalize(marker_embs, p=2, dim=1)
        sim = (cell_norm @ marker_norm.T) 

        sim = sim / self.temp 


        sim_loss = self.sim_ce_loss(sim, cat_labels)

        # ---------------------------
        # 3. Hard negative separation
        # ---------------------------
        hard_loss = torch.tensor(0.0).to(cell_embs.device)
        if self.hard_classes is not None:
            hard_loss = self.compute_hard_pair_loss(cell_embs, cat_labels, self.hard_classes)
        λ_mlm   = 1   # or 0.02–0.05
        λ_gauss = 0.2  # or 0.03–0.07
        λ_sim   = 4 #0.5
        λ_hard  = 1 #6 #1.0

        print('mlm_loss:', mlm_loss, 'gauss_loss:', gauss_loss, 'sim_loss:', sim_loss, 'hard_loss:', hard_loss)

        total_loss = (
             λ_mlm *  mlm_loss
            +λ_gauss * gauss_loss
            +λ_sim * sim_loss
            +λ_hard * hard_loss
        )
        print('total_loss:', total_loss)

        if not self.training:
            pred_probs = F.softmax(masked_logits / 0.07, dim=-1)
            embedding_layer = self.cell_encoder.bert.embeddings.word_embeddings
            
            # True embeddings
            true_embeddings = embedding_layer(masked_targets)  # [N_mask, D]

            # All token embeddings
            all_embeddings = embedding_layer.weight  # [V, D]

            # Predicted embedding = probability-weighted sum
            pred_embeddings = pred_probs @ all_embeddings  # [N_mask, D]
            dummy_logits = torch.zeros(
                (cell_embs.size(0), 1),
                device=cell_embs.device,
                dtype=cell_embs.dtype
            )
            return {
                "loss": total_loss,
                "logits": dummy_logits, 
                "true_embeddings": true_embeddings,
                "pred_embeddings": pred_embeddings,
            }

        # During training → only return loss
        
        return {"loss": total_loss}

class SCRLEvolve_No_MLM(nn.Module):
    def __init__(
        self, 
        cell_encoder,
        marker_encoder,
        marker_dataset,
        hard_classes=None,
        margin = 0.1,
        temp = 0.07
    ):
        super().__init__()
        self.cell_encoder = cell_encoder
        self.marker_encoder = marker_encoder
        self.marker_dataset = marker_dataset
        self.margin = margin
        self.hard_classes = hard_classes
        self.temp = temp

        self.sim_ce_loss = nn.CrossEntropyLoss()

        for p in self.marker_encoder.parameters():
            p.requires_grad = True
        

    # --------Marker Pooling --------
    def _get_cls_embedding(self, hidden_state, pooler_output=None):
        if hidden_state is not None and hidden_state.dim() == 3:
            return hidden_state[:, 0, :]
        elif pooler_output is not None:
            return pooler_output
        elif hidden_state is not None and hidden_state.dim() == 2:
            return hidden_state
        else:
            raise ValueError("Unexpected hidden state shape")
    
    def compute_hard_pair_loss(self, cell_embs, labels, hard_classes, margin = 0.1):
        pairs = []
        B = labels.size(0)

        for i in range(B):
            li = labels[i].item()
            if li not in hard_classes:
                continue

            hard_set = set(hard_classes[li])

            for j in range(B):
                if i == j:
                    continue
                if labels[j].item() in hard_set:
                    pairs.append((i, j))

        if len(pairs) == 0:
            return torch.tensor(0.0, device=cell_embs.device)

        i_idx = torch.tensor([i for i, _ in pairs], device=cell_embs.device)
        j_idx = torch.tensor([j for _, j in pairs], device=cell_embs.device)

        emb_i = cell_embs[i_idx]
        emb_j = cell_embs[j_idx]

        emb_i = F.normalize(emb_i, p=2, dim=1)
        emb_j = F.normalize(emb_j, p=2, dim=1)

        # push apart
        loss = torch.clamp(F.cosine_similarity(emb_i, emb_j) - margin, min=0).mean()
        return loss


    # -------- Marker embeddings --------
    def compute_all_marker_embs(self):
        loader = DataLoader(
            self.marker_dataset,
            batch_size=64,
            shuffle=False,
            collate_fn=DataCollatorForCRL_Markers(),
        )
        all_embs = []
        for d in loader:
            out = self.marker_encoder(
                input_ids=d["input_ids"].to(self.marker_encoder.device),
                attention_mask=d["attention_mask"].to(self.marker_encoder.device),
            )
            marker_emb = self._get_cls_embedding(out.last_hidden_state, out.pooler_output)
            all_embs.append(marker_emb)
        return torch.cat(all_embs, dim=0)  # [C, D]


    # =========================================================
    #                     FORWARD PASS
    # =========================================================
    def forward(self, input_ids=None, attention_mask=None, labels=None, cat_labels=None, **kwargs):

        cell = self.cell_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels = labels
        )
        sequence_output = cell["sequence_output"]
        cell_embs = cell["cellemb"]
        masked_logits = cell["logits"][cell["mask_indices"]]   # [N_masked, vocab]
        masked_targets = cell["original_masked_values"].long()

        mlm_loss = cell["loss"]
        gauss_loss = cell['gauss_loss']

        marker_embs = self.compute_all_marker_embs()
        cell_norm = F.normalize(cell_embs, p=2, dim=1)
        marker_norm = F.normalize(marker_embs, p=2, dim=1)
        sim = (cell_norm @ marker_norm.T) 

        sim = sim / self.temp 


        sim_loss = self.sim_ce_loss(sim, cat_labels)

        # ---------------------------
        # 3. Hard negative separation
        # ---------------------------
        hard_loss = torch.tensor(0.0).to(cell_embs.device)
        if self.hard_classes is not None:
            hard_loss = self.compute_hard_pair_loss(cell_embs, cat_labels, self.hard_classes)
        λ_mlm   = 0   # or 0.02–0.05
        λ_gauss = 0   # or 0.03–0.07
        λ_sim   = 2#4 #0.5
        λ_hard  = 0.00000005 #6 #1.0

        print('mlm_loss:', mlm_loss, 'gauss_loss:', gauss_loss, 'sim_loss:', sim_loss, 'hard_loss:', hard_loss)

        total_loss = (
             λ_mlm *  mlm_loss
            +λ_gauss * gauss_loss
            +λ_sim * sim_loss
            +λ_hard * hard_loss
        )
        print('total_loss:', total_loss)

        if not self.training:
            pred_probs = F.softmax(masked_logits / 0.07, dim=-1)
            embedding_layer = self.cell_encoder.bert.embeddings.word_embeddings
            
            # True embeddings
            true_embeddings = embedding_layer(masked_targets)  # [N_mask, D]

            # All token embeddings
            all_embeddings = embedding_layer.weight  # [V, D]

            # Predicted embedding = probability-weighted sum
            pred_embeddings = pred_probs @ all_embeddings  # [N_mask, D]
            dummy_logits = torch.zeros(
                (cell_embs.size(0), 1),
                device=cell_embs.device,
                dtype=cell_embs.dtype
            )
            return {
                "loss": total_loss,
                "logits": dummy_logits, 
                "true_embeddings": true_embeddings,
                "pred_embeddings": pred_embeddings,
            }

        # During training → only return loss
        
        return {"loss": total_loss}

class SCRLEvolve_No_Hard(nn.Module):
    def __init__(
        self, 
        cell_encoder,
        marker_encoder,
        marker_dataset,
        hard_classes=None,
        margin = 0.1,
        temp = 0.07
    ):
        super().__init__()
        self.cell_encoder = cell_encoder
        self.marker_encoder = marker_encoder
        self.marker_dataset = marker_dataset
        self.margin = margin
        self.hard_classes = hard_classes
        self.temp = temp

        self.sim_ce_loss = nn.CrossEntropyLoss()

        for p in self.marker_encoder.parameters():
            p.requires_grad = True
        

    # --------Marker Pooling --------
    def _get_cls_embedding(self, hidden_state, pooler_output=None):
        if hidden_state is not None and hidden_state.dim() == 3:
            return hidden_state[:, 0, :]
        elif pooler_output is not None:
            return pooler_output
        elif hidden_state is not None and hidden_state.dim() == 2:
            return hidden_state
        else:
            raise ValueError("Unexpected hidden state shape")
    
    def compute_hard_pair_loss(self, cell_embs, labels, hard_classes, margin = 0.1):
        pairs = []
        B = labels.size(0)

        for i in range(B):
            li = labels[i].item()
            if li not in hard_classes:
                continue

            hard_set = set(hard_classes[li])

            for j in range(B):
                if i == j:
                    continue
                if labels[j].item() in hard_set:
                    pairs.append((i, j))

        if len(pairs) == 0:
            return torch.tensor(0.0, device=cell_embs.device)

        i_idx = torch.tensor([i for i, _ in pairs], device=cell_embs.device)
        j_idx = torch.tensor([j for _, j in pairs], device=cell_embs.device)

        emb_i = cell_embs[i_idx]
        emb_j = cell_embs[j_idx]

        emb_i = F.normalize(emb_i, p=2, dim=1)
        emb_j = F.normalize(emb_j, p=2, dim=1)

        # push apart
        loss = torch.clamp(F.cosine_similarity(emb_i, emb_j) - margin, min=0).mean()
        return loss


    # -------- Marker embeddings --------
    def compute_all_marker_embs(self):
        loader = DataLoader(
            self.marker_dataset,
            batch_size=64,
            shuffle=False,
            collate_fn=DataCollatorForCRL_Markers(),
        )
        all_embs = []
        for d in loader:
            out = self.marker_encoder(
                input_ids=d["input_ids"].to(self.marker_encoder.device),
                attention_mask=d["attention_mask"].to(self.marker_encoder.device),
            )
            marker_emb = self._get_cls_embedding(out.last_hidden_state, out.pooler_output)
            all_embs.append(marker_emb)
        return torch.cat(all_embs, dim=0)  # [C, D]


    # =========================================================
    #                     FORWARD PASS
    # =========================================================
    def forward(self, input_ids=None, attention_mask=None, labels=None, cat_labels=None, **kwargs):

        cell = self.cell_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels = labels
        )
        sequence_output = cell["sequence_output"]
        cell_embs = cell["cellemb"]
        masked_logits = cell["logits"][cell["mask_indices"]]   # [N_masked, vocab]
        masked_targets = cell["original_masked_values"].long()

        mlm_loss = cell["loss"]
        gauss_loss = cell['gauss_loss']

        marker_embs = self.compute_all_marker_embs()
        cell_norm = F.normalize(cell_embs, p=2, dim=1)
        marker_norm = F.normalize(marker_embs, p=2, dim=1)
        sim = (cell_norm @ marker_norm.T) 

        sim = sim / self.temp 


        sim_loss = self.sim_ce_loss(sim, cat_labels)

        # ---------------------------
        # 3. Hard negative separation
        # ---------------------------
        hard_loss = torch.tensor(0.0).to(cell_embs.device)
        if self.hard_classes is not None:
            hard_loss = self.compute_hard_pair_loss(cell_embs, cat_labels, self.hard_classes)
        λ_mlm   = 1   # or 0.02–0.05
        λ_gauss = 0   # or 0.03–0.07
        λ_sim   = 2#4 #0.5
        λ_hard  = 0 #6 #1.0

        print('mlm_loss:', mlm_loss, 'gauss_loss:', gauss_loss, 'sim_loss:', sim_loss, 'hard_loss:', hard_loss)

        total_loss = (
             λ_mlm *  mlm_loss
            +λ_gauss * gauss_loss
            +λ_sim * sim_loss
            +λ_hard * hard_loss
        )
        print('total_loss:', total_loss)

        if not self.training:
            pred_probs = F.softmax(masked_logits / 0.07, dim=-1)
            embedding_layer = self.cell_encoder.bert.embeddings.word_embeddings
            
            # True embeddings
            true_embeddings = embedding_layer(masked_targets)  # [N_mask, D]

            # All token embeddings
            all_embeddings = embedding_layer.weight  # [V, D]

            # Predicted embedding = probability-weighted sum
            pred_embeddings = pred_probs @ all_embeddings  # [N_mask, D]
            dummy_logits = torch.zeros(
                (cell_embs.size(0), 1),
                device=cell_embs.device,
                dtype=cell_embs.dtype
            )
            return {
                "loss": total_loss,
                "logits": dummy_logits, 
                "true_embeddings": true_embeddings,
                "pred_embeddings": pred_embeddings,
            }

        # During training → only return loss
        
        return {"loss": total_loss}
        
class SCRLEvolve_CellClassification(nn.Module):
    def __init__(
        self,
        cell_encoder,
        marker_encoder,
        marker_dataset,
        alpha_dataset,
        device,
        hard_classes=None,
        gamma=3,
        tau=0.05,
        margin=0.01,
        temp = 0.05,
    ):
        super().__init__()
        self.cell_encoder = cell_encoder
        self.marker_encoder = marker_encoder
        self.marker_dataset = marker_dataset
        self.tau = tau
        self.gamma = gamma
        self.margin = margin
        self.device = device
        self.hard_classes = hard_classes
        self.temp = temp

        # -----------------------------
        # 1. Compute class weights for CE
        # -----------------------------
        alpha_dict = compute_alpha_from_dataset(alpha_dataset)
        num_classes = max(alpha_dict.keys()) + 1
        self.num_classes = num_classes

        alpha_tensor = torch.zeros(num_classes)
        for cid, w in alpha_dict.items():
            alpha_tensor[cid] = w

        ce_weights = alpha_tensor * num_classes
        print(f"CE weight range = [{ce_weights.min():.4f}, {ce_weights.max():.4f}]")

        self.ce_loss_fn = nn.CrossEntropyLoss(weight=ce_weights.to(device))
        self.sim_ce_loss = nn.CrossEntropyLoss()

        # Marker encoder trainable
        for p in self.marker_encoder.parameters():
            p.requires_grad = True

        # -----------------------------
        # 2. Gating network: PER-CLASS
        # -----------------------------
        self.class_gate = nn.Parameter(torch.ones(num_classes))
        


    # -------- Pooling --------
    def _get_cls_embedding(self, hidden_state, pooler_output=None):
        if hidden_state is not None and hidden_state.dim() == 3:
            return hidden_state[:, 0, :]
        elif pooler_output is not None:
            return pooler_output
        elif hidden_state is not None and hidden_state.dim() == 2:
            return hidden_state
        else:
            raise ValueError("Unexpected hidden state shape")


    # -------- Marker embeddings --------
    def compute_all_marker_embs(self):
        loader = DataLoader(
            self.marker_dataset,
            batch_size=64,
            shuffle=False,
            collate_fn=DataCollatorForCRL_Markers(),
        )
        all_embs = []
        for d in loader:
            out = self.marker_encoder(
                input_ids=d["input_ids"].to(self.device),
                attention_mask=d["attention_mask"].to(self.device),
            )
            marker_emb = self._get_cls_embedding(out.last_hidden_state, out.pooler_output)
            all_embs.append(marker_emb)
        return torch.cat(all_embs, dim=0)  # [C, D]


    # -------- Hard negative separation --------
    def compute_hard_pair_loss(self, cell_embs, labels, hard_classes):
        pairs = []
        B = labels.size(0)

        for i in range(B):
            li = labels[i].item()
            if li not in hard_classes:
                continue

            hard_set = set(hard_classes[li])

            for j in range(B):
                if i == j:
                    continue
                if labels[j].item() in hard_set:
                    pairs.append((i, j))

        if len(pairs) == 0:
            return torch.tensor(0.0, device=self.device)

        i_idx = torch.tensor([i for i, _ in pairs], device=self.device)
        j_idx = torch.tensor([j for _, j in pairs], device=self.device)

        emb_i = cell_embs[i_idx]
        emb_j = cell_embs[j_idx]

        emb_i = F.normalize(emb_i, p=2, dim=1)
        emb_j = F.normalize(emb_j, p=2, dim=1)
        
        # push apart
        loss = torch.clamp(F.cosine_similarity(emb_i, emb_j) - self.margin, min=0).mean()
        return loss

    # =========================================================
    #                     FORWARD PASS
    # =========================================================
    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        if input_ids is not None:
            input_ids = input_ids.to(self.device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        if labels is not None:
            labels = labels.to(self.device)

        # ---------------------------
        # 1. Cell encoder forward
        # ---------------------------
        out_cell = self.cell_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )

        cell_embs = self._get_cls_embedding(out_cell.hidden_states[-1])
        cell_ce_logits = out_cell.logits   # [B, C]

        ce_loss_cell = self.ce_loss_fn(cell_ce_logits, labels)

        # ---------------------------
        # 2. Marker similarity logits
        # ---------------------------
        marker_embs = self.compute_all_marker_embs()  # [C, D]

        cell_norm = F.normalize(cell_embs, p=2, dim=1)
        marker_norm = F.normalize(marker_embs, p=2, dim=1)

        sim = (cell_norm @ marker_norm.T)  
        sim = sim / self.temp    # [B, C]
        
        sim_loss = self.sim_ce_loss(sim, labels)

        # ---------------------------
        # 3. Hard negative separation
        # ---------------------------
        #hard_loss = torch.tensor(0.0, device=self.device)
        #if self.hard_classes is not None:
        #    hard_loss = self.compute_hard_pair_loss(cell_embs, labels, self.hard_classes)
        
        # ---------------------------
        # 5. Total loss (static weights)
        # ---------------------------
        total_loss = (
              ce_loss_cell
            #+ 0.5 * sim_loss
            #+ 1.5 * hard_loss
        )

        return {
            "loss": total_loss,
            "logits": cell_ce_logits
        }






