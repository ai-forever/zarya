# HF-compatible implementation of the `Zarya` text diffusion model.
# It wraps an unmodified causal backbone (`Qwen3ForCausalLM` by default) and overrides only generation
# (`generate`, `generate_samples`, `generate_slotted`) and training (`forward` with `labels`).
import inspect
import os
import re
import warnings
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional, Union

import numpy as np  # noqa: F401
import torch
import transformers
from torch import nn
from torch.distributions.binomial import Binomial
from torch.nn.functional import cross_entropy, pad, softmax
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoConfig, AutoModel, DynamicCache
from transformers.cache_utils import Cache, StaticCache
from transformers.configuration_utils import PretrainedConfig
from transformers.generation import RepetitionPenaltyLogitsProcessor
from transformers.generation.configuration_utils import GenerationMode
from transformers.generation.logits_process import LogitsProcessorList
from transformers.generation.stopping_criteria import MaxLengthCriteria, StoppingCriteriaList
from transformers.generation.utils import ALL_CACHE_NAMES, GenerateOutput, GenerationMixin
from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_utils import PreTrainedModel
from transformers.processing_utils import Unpack
from transformers.utils import ModelOutput, TransformersKwargs, can_return_tuple, logging

try:
    from transformers.utils.generic import merge_with_config_defaults
except ImportError:
    from transformers.utils.generic import check_model_inputs as merge_with_config_defaults

try:
    from transformers.distributed.fsdp import is_fsdp_managed_module
except ImportError:
    from transformers.integrations.fsdp import is_fsdp_managed_module

try:
    from transformers.distributed.utils import _get_torch_distributed_world_size
except ImportError:
    from transformers.pytorch_utils import _torch_distributed_available

    def _is_torch_distributed_initialized() -> bool:
        if not _torch_distributed_available:
            return False
        return torch.distributed.is_initialized()

    def _get_torch_distributed_world_size() -> int:
        if not _is_torch_distributed_initialized():
            return 1
        return torch.distributed.get_world_size()


try:
    from transformers.generation.utils import GENERATION_MODES_MAPPING
except ImportError:
    GENERATION_MODES_MAPPING = {
        GenerationMode.SAMPLE: "_sample",
        GenerationMode.GREEDY_SEARCH: "_sample",
        GenerationMode.BEAM_SEARCH: "_beam_search",
        GenerationMode.BEAM_SAMPLE: "_beam_search",
        GenerationMode.ASSISTED_GENERATION: "_assisted_decoding",
        # Deprecated methods
        GenerationMode.DOLA_GENERATION: "transformers-community/dola",
        GenerationMode.CONTRASTIVE_SEARCH: "transformers-community/contrastive-search",
        GenerationMode.GROUP_BEAM_SEARCH: "transformers-community/group-beam-search",
        GenerationMode.CONSTRAINED_BEAM_SEARCH: "transformers-community/constrained-beam-search",
    }

try:
    from transformers.utils.generic import is_flash_attention_requested
except ImportError:

    def is_flash_attention_requested(
        config=None,
        requested_attention_implementation: Optional[str] = None,
        version: Optional[Union[int, list[int]]] = None,
    ) -> bool:
        """
        Checks whether some flavor of flash attention is requested or not. Optionally, checks for specific versions of
        flash attention.

        This is checked against one of the two arguments, i.e. either the `config` or the directly passed value
        `requested_attention_implementation`. Otherwise, an error will be raised (ambiguity).

        The different versions of flash attention are usually
        - Implementations based on the original flash attention repo: https://github.com/Dao-AILab/flash-attention
        - Kernels implementations such as: https://huggingface.co/kernels-community/vllm-flash-attn3
        """
        if config is not None and requested_attention_implementation is not None:
            raise ValueError(
                "Requested attention implementation is ambiguous: "
                "Please pass either the config or the name of the attention implementation, not both."
            )

        if config is not None:
            checked_attention_implementation = config._attn_implementation
        else:
            checked_attention_implementation = requested_attention_implementation

        # theoretically can happen, equivalent to default implementation (sdpa/eager)
        if checked_attention_implementation is None:
            return False

        # If a specific version is requested, look for a pattern of type "flash...{version}"
        if version is not None:
            if isinstance(version, int):
                version = [version]
            return any(re.match(r".*flash.*" + str(v), checked_attention_implementation) is not None for v in version)

        # Otherwise, just check "flash" is in the attention implementation
        return "flash" in checked_attention_implementation


if TYPE_CHECKING:
    from transformers.generation.streamers import BaseStreamer

# Model configuration (`ZaryaConfig`) and generation configuration (`ZaryaGenerationConfig`)
# shipped next to this file in the checkpoint directory.
from .configuration import ZaryaConfig
from .generation_utils import ZaryaGenerationConfig

logger = logging.get_logger(__name__)  # pylint: disable=invalid-name
logger.setLevel(logging.INFO)

# Module-level device flag: `CUDA_AVAIL` is used to detect if CUDA is available.
CUDA_AVAIL = torch.cuda.is_available()


@dataclass
class ZaryaGenerationOutput(ModelOutput):
    """
    Output class for Zarya generation.

    Returned by `generate` / `generate_slotted` when `return_dict_in_generate=True`, otherwise a plain
    `torch.LongTensor` is returned.

    Args:
        sequences (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
            The generated sequences, including the prompt if `input_ids` was provided to the `generate` method.
        scores (`None`):
            Unused. Kept in the interface for BC.
        logits (`None`):
            Unused. Kept in the interface for BC.
        attentions (`tuple(tuple(torch.FloatTensor))`, *optional*, returned when `output_attentions=True`):
            Unused. Kept in the interface for BC.
        hidden_states (`None`):
            Unused. Kept in the interface for BC.
        past_key_values (`Cache`):
            The cache used for generation. It can be passed to subsequent calls to `generate` to speed up generation,
            in multi-turn sessions.
        tokens_per_forward (`torch.LongTensor` of shape (`batch_size`)):
            The number of tokens per forward in this `generate` call, for each member in the batch. This is often
            used as a secondary evaluation metric for text diffusion models.

    Actual contents in slotted mode: `sequences` holds prompt tokens plus generated tokens (truncated at the
    first EOS); in slotted mode `tokens_per_forward` is a `float` = sum of TPF contributions / number of
    forward passes (in `generate` it is averaged over the batch). `scores`, `logits`, `attentions` and
    `hidden_states` are never filled (kept for BC with the AR API).
    """

    sequences: torch.LongTensor
    scores: Optional[tuple[torch.FloatTensor]] = None  # Unused for now, kept in the interface for BC with AR generation
    logits: Optional[tuple[torch.FloatTensor]] = None  # Unused for now, kept in the interface for BC with AR generation
    attentions: Optional[tuple[tuple[torch.FloatTensor]]] = (
        None  # Unused for now, kept in the interface for BC with AR generation
    )
    hidden_states: Optional[tuple[tuple[torch.FloatTensor]]] = (
        None  # Unused for now, kept in the interface for BC with AR generation
    )
    past_key_values: Optional[Cache] = None
    tokens_per_forward: Optional[int] = None


class DiffusionDynamicCache(DynamicCache):
    """`DynamicCache` with a bulk write of key/value pairs, used by the slotted generation algorithm.

    Everything else (element access, `crop`, `batch_select_indices`, `batch_repeat_interleave`,
    `get_seq_length`, `activate_past_recording`) is inherited from `DynamicCache`.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def full_update(
        self,
        new_kv: tuple,
        cache_kwargs: Optional[dict[str, Any]] = None,
    ):
        """Write key/value tensors into the existing layers of the cache.

        Args:
            new_kv: iterable of `(key_states, value_states)` pairs, one per layer; the pair at position
                `layer_idx` is written into `self.layers[layer_idx]`.
            cache_kwargs: optional extra kwargs forwarded to the layer `update` as the third positional
                argument.

        Returns:
            None. The cache is modified in place; layer `update` appends to the stored K/V of that layer.
            The number of layers must already exist in the cache (layers are not created here).
        """
        for layer_idx, (key_states, value_states) in enumerate(new_kv):
            self.layers[layer_idx].update(key_states, value_states, cache_kwargs)


@dataclass
class TextDiffusionLMOutputWithPast(ModelOutput):
    """
    Base class for causal language model (or autoregressive) outputs.

    Args:
        loss (`torch.FloatTensor` of shape `(1,)`, *optional*, returned when `labels` is provided):
            Language modeling loss (for next-token prediction).
        logits (`torch.FloatTensor` of shape `(batch_size, sequence_length, config.vocab_size)`):
            Prediction scores of the language modeling head (scores for each vocabulary token before SoftMax).
        past_key_values (`Cache`, *optional*, returned when `use_cache=True` is passed or when `config.use_cache=True`):
            It is a [`~cache_utils.Cache`] instance. For more details, see our [kv cache guide](https://huggingface.co/docs/transformers/en/kv_cache).

            Contains pre-computed hidden-states (key and values in the self-attention blocks) that can be used (see
            `past_key_values` input) to speed up sequential decoding.
        hidden_states (`tuple(torch.FloatTensor)`, *optional*, returned when `output_hidden_states=True` is passed or when `config.output_hidden_states=True`):
            Tuple of `torch.FloatTensor` (one for the output of the embeddings, if the model has an embedding layer, +
            one for the output of each layer) of shape `(batch_size, sequence_length, hidden_size)`.

            Hidden-states of the model at the output of each layer plus the optional initial embedding outputs.
        attentions (`tuple(torch.FloatTensor)`, *optional*, returned when `output_attentions=True` is passed or when `config.output_attentions=True`):
            Tuple of `torch.FloatTensor` (one for each layer) of shape `(batch_size, num_heads, sequence_length,
            sequence_length)`.

            Attentions weights after the attention softmax, used to compute the weighted average in the self-attention
            heads.

    Training-specific fields filled by `Zarya.forward`:
        `loss_seq` (`torch.FloatTensor`): AR / cross-entropy part of the loss (`tensor([0.])` when it is disabled).
        `loss_dif` (`torch.FloatTensor`): MDM (masked-token) part of the loss (`tensor([0.])` when disabled).
        `acc_seq` (`torch.FloatTensor`): fraction of correctly predicted targets among non-`-100` AR targets;
            `None` if the AR branch was not computed.
        `acc_dif` (`torch.FloatTensor`): same as `acc_seq` for the MDM branch.
        `loss` = `diffusion_loss_proportion * loss_dif + (1 - diffusion_loss_proportion) * loss_seq`.
        `logits` depends on the branch: raw backbone logits (slotted training), the reordered MDM logits
        (non-slotted inference) or the sum of the logits of the AR and diffusion passes
        (non-slotted training).
    """

    loss: Optional[torch.FloatTensor] = None
    logits: Optional[torch.FloatTensor] = None
    past_key_values: Optional[Cache] = None
    hidden_states: Optional[tuple[torch.FloatTensor, ...]] = None
    attentions: Optional[tuple[torch.FloatTensor, ...]] = None
    loss_seq: Optional[torch.FloatTensor] = None
    loss_dif: Optional[torch.FloatTensor] = None
    acc_seq: Optional[torch.FloatTensor] = None
    acc_dif: Optional[torch.FloatTensor] = None


def _apply_repetition_penalty(logits: torch.FloatTensor, cur_x: torch.LongTensor, repetition_penalty: float):
    """Apply repetition penalty to logits using RepetitionPenaltyLogitsProcessor.

    Args:
        logits: `(batch_size, seq_len, vocab_size)` logits to penalize.
        cur_x: `(batch_size, context_len)` already accepted context (prompt + accepted tokens). Its tokens
            are the ones penalized.
        repetition_penalty: HF penalty factor; `1.0` means no penalty.

    Returns:
        Logits of the same shape. With `repetition_penalty == 1.0` the input object itself is returned;
        otherwise a new tensor where every position `i` was penalized against the full `cur_x` (the penalty
        does not depend on the position), using `RepetitionPenaltyLogitsProcessor`.
    """
    if repetition_penalty == 1.0:
        return logits
    rep_penalty_proc = RepetitionPenaltyLogitsProcessor(penalty=repetition_penalty)
    processed_scores = torch.empty_like(logits)
    for idx in torch.arange(logits.shape[1], device=logits.device):
        processed_scores[:, idx, :] = rep_penalty_proc(cur_x, logits[:, idx, :])
    return processed_scores


def _shift_logits_for_ar(logits: torch.FloatTensor) -> torch.FloatTensor:
    """Shift logits right by one position for autoregressive prediction.

    In autoregressive generation, we predict token t+1 from tokens 1..t,
    so we shift logits right by one position.

    Args:
        logits: `(batch_size, seq_len, vocab_size)`.

    Returns:
        `(batch_size, seq_len, vocab_size)` where position 0 repeats the original position 0 and position
        `t > 0` holds the original logits of position `t - 1`.
    """
    return torch.cat([logits[:, :1], logits[:, :-1]], dim=1)


def _compute_token_probabilities(logits: torch.FloatTensor, tokens: torch.LongTensor) -> torch.FloatTensor:
    """Softmax over logits, then gather probability of `tokens`.

    Args:
        logits: `(batch_size, seq_len, vocab_size)`.
        tokens: `(batch_size, seq_len)` token ids to score.

    Returns:
        `(batch_size, seq_len)` probability assigned by the softmax of `logits` to each token in `tokens`.
    """
    probs = softmax(logits, dim=-1)
    return torch.gather(probs, dim=-1, index=torch.unsqueeze(tokens, -1)).squeeze(-1)


def _remove_accepted_slots(slots_x: torch.LongTensor, slots_pos_ids: torch.LongTensor, indices_to_remove: set):
    """Remove accepted slot indices from slot tensors and return the filtered pair.

    Args:
        slots_x: `(batch_size, num_slots, slot_size)` slot token ids.
        slots_pos_ids: `(batch_size, num_slots, slot_size)` slot position ids.
        indices_to_remove: set of slot indices (along `dim=1`) to drop.

    Returns:
        `(slots_x, slots_pos_ids)` pair with the slots at `indices_to_remove` removed. Slots are kept in
        their original order; an empty set returns both tensors unchanged (same objects).
    """
    keep_mask = torch.ones(slots_x.shape[1], dtype=torch.bool, device=slots_x.device)
    keep_mask[list(indices_to_remove)] = False
    return slots_x[:, keep_mask, :], slots_pos_ids[:, keep_mask, :]


def _verify_and_update_probs(
    model: Callable,
    input_ids: torch.LongTensor,
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    past_key_values: DiffusionDynamicCache,
    cur_x: torch.LongTensor,
    temperature: int,
    repetition_penalty: float,
):
    """
    One forward pass, return AR-shifted token probabilities and model outputs.

    This is the core verification pattern:
      forward → AR-shift → temperature scaling → rep penalty → softmax + gather

    Args:
        model: callable, either the model itself or its compiled wrapper. Called with `input_ids`,
            `position_ids`, `attention_mask`, `past_key_values`, `use_cache=True` and
            `logits_to_keep=input_ids.shape[1]`.
        input_ids: `(1, n)` tokens to verify.
        position_ids: `(1, n)` positions of those tokens.
        attention_mask: `(1, context_len + n)` mask or `None` (then the backbone handles it itself).
        past_key_values: `DiffusionDynamicCache` with the already accepted context; the forward pass
            appends `n` positions to it (`use_cache=True`).
        cur_x: `(1, context_len)` accepted context used by the repetition penalty.
        temperature: scaling is applied only when `0 < temperature < 1`; values `>= 1` leave the logits
            unchanged.
        repetition_penalty: HF repetition penalty; `1.0` disables it.

    Returns:
        `(probs, outputs)`: `probs` is `(1, n)` - the probability of each supplied token when predicted from
        the previous position (after the AR shift, optional temperature scaling and repetition penalty);
        `outputs` is the raw backbone output whose `logits` are unshifted and whose `past_key_values` is the
        extended cache.
    """
    outputs = model(
        input_ids=input_ids,
        position_ids=position_ids,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        use_cache=True,
        logits_to_keep=input_ids.shape[1],  # Calculate logits for the generated portion only
    )
    # Get autoregressive logits for verification
    logits = outputs.logits
    # Shift logits for AR (like in generation) to predict tokens in supplied positions
    logits = _shift_logits_for_ar(logits)
    if 0 < temperature < 1:
        logits = logits / temperature
    logits = _apply_repetition_penalty(logits, cur_x, repetition_penalty)
    return _compute_token_probabilities(logits, input_ids), outputs


def _sort_indices_only(
    indices: torch.Tensor,
    shuffle: bool,
    mask_token_id: int,
    masked: Optional[torch.Tensor] = None,
    masked_unshuffle: Optional[torch.Tensor] = None,
    keep_masks_unshuffled: bool = False,
) -> torch.Tensor:
    """Build a sort permutation that puts unmasked tokens first and masked tokens after them.

    Args:
        indices: `(batch_size, seq_len)` token ids (used to derive `masked` when it is not given).
        shuffle: if `True`, masked tokens are ordered randomly; if `False`, masked tokens keep their
            left-to-right order.
        mask_token_id: id of the mask token used to detect masked positions.
        masked: optional `(batch_size, seq_len)` boolean mask of masked positions; defaults to
            `indices == mask_token_id`.
        masked_unshuffle: optional boolean mask of masked positions whose order is kept left-to-right when
            `keep_masks_unshuffled=True`; defaults to `masked`.
        keep_masks_unshuffled: only meaningful together with `shuffle=True`; forces the positions selected
            by `masked_unshuffle` to be ordered left-to-right (used for the sequential phase).

    Returns:
        `(batch_size, seq_len)` permutation such that `gather(indices, 1, perm)` places all unmasked tokens
        first (in their original order) followed by the masked tokens. Uses the global `torch.rand`
        generator when `shuffle=True`, so results are reproducible only under a fixed seed.
    """
    if masked is None:
        masked = indices == mask_token_id
    if shuffle:
        offsets = torch.rand(indices.shape).to(device=indices.device) * 0.9
        if keep_masks_unshuffled:
            if masked_unshuffle is None:
                masked_unshuffle = masked
            # induce left-to-right order within masked tokens
            # only for sequential part
            offsets[masked_unshuffle] = torch.linspace(1, 2, torch.sum(masked_unshuffle)).to(device=indices.device)
    else:
        offsets = torch.linspace(0, 0.9, indices.shape[1]).to(device=indices.device)
    sort_idx = (masked + offsets).argsort(descending=False)
    return sort_idx


def _init_generation_state(prompt: torch.Tensor, gen_length: int, mask_id: int, batch_size: int = 1, **kwargs):
    """Prepare mask tokens, position IDs, and initial context.

    Handles both cases: prompt with/without mask tokens. Only the first row of `prompt` is used to inspect
    the prompt structure, so the returned context describes a single sequence.

    Args:
        prompt: `(batch_size, prompt_len)` already tokenized prompt (may contain mask tokens).
        gen_length: number of tokens to generate (the mask fill length for prompts without masks).
        mask_id: id of the mask token.
        batch_size: batch size used for the freshly created `gen_x` masks.
        **kwargs: `attention_mask` `(batch_size, prompt_len)` (optional, all ones by default) and
            `position_ids` `(batch_size, prompt_len)` (required in the branch that rebuilds the prompt).

    Returns:
        `(gen_x, gen_pos_ids, cur_x, prompt_pos_ids, attention_mask)`:
            `gen_x` - `(batch_size, n_gen)` mask tokens to be filled;
            `gen_pos_ids` - `(1, n_gen)` positions of those masks;
            `cur_x` - the known context (the prompt, or its non-masked tokens when the prompt contained
            masks), one row;
            `prompt_pos_ids` - `(1, prompt_len)` positions of `cur_x`;
            `attention_mask` - `(1, prompt_len)` mask matching `cur_x`.
        Branch 1 (the prompt contains at least one mask, e.g. fill-in-the-middle): the masks are moved out of
        the prompt into `gen_x`, and the remaining prompt tokens and positions are compacted; if
        `gen_length` exceeds the number of masks, the leftover masks are appended after the last position.
        Branch 2 (no masks in the prompt, e.g. prefix completion): `gen_x` holds `gen_length` masks placed at
        positions `prompt_len .. prompt_len + gen_length - 1`, and the prompt is kept as is.
    """
    attention_mask = kwargs.get("attention_mask")
    position_ids = kwargs.get("position_ids")
    device = prompt.device

    masked = prompt == mask_id
    if attention_mask is not None:
        masked = torch.logical_and(masked, attention_mask)
    else:
        attention_mask = torch.ones_like(prompt, device=device)

    prompt_len = prompt.shape[1]
    masked_tokens_count = masked.sum(dim=-1)

    if masked_tokens_count.gt(0).any():
        leftover = gen_length - masked_tokens_count.max()
        # Prompt contains mask tokens — extract them into gen_x, reorder prompt.
        gen_x = torch.full((batch_size, masked_tokens_count.max()), mask_id, dtype=torch.long, device=device)
        # Extract positions of mask tokens in prompt
        # These are the positions that need to be generated
        gen_pos_ids = position_ids[0][masked[0]].unsqueeze(0).to(device)

        # Extract non-mask tokens and their positions
        # Reorder prompt: non-mask tokens first, then mask tokens will be processed
        non_mask_ids = prompt[0][~masked[0]]
        non_mask_pos = position_ids[0][~masked[0]]
        non_mask_attn = attention_mask[0][~masked[0]]
        # modify original prompt (reorder)
        prompt = non_mask_ids.unsqueeze(0).to(device)
        position_ids = non_mask_pos.unsqueeze(0).to(device)
        attention_mask = non_mask_attn.unsqueeze(0).to(device)

        if leftover > 0:
            extra_x = torch.full((batch_size, leftover), mask_id, dtype=torch.long, device=device)
            gen_x = torch.cat((gen_x, extra_x), dim=1)
            extra_pos = torch.arange(
                position_ids.max() + 1,
                position_ids.max() + 1 + leftover,
                dtype=torch.long,
                device=device,
            ).unsqueeze(0)
            gen_pos_ids = torch.cat((gen_pos_ids, extra_pos), dim=1)
    else:
        # ======================================================
        # USUAL GENERATION: Prefix completion (no masks in prompt)
        # ======================================================
        # Initialize generated sequence with mask tokens
        # Mask tokens will be filled in by the model during generation
        gen_x = torch.full((batch_size, gen_length), mask_id, dtype=torch.long, device=device)
        gen_pos_ids = torch.arange(prompt_len, prompt_len + gen_length, dtype=torch.long, device=device).unsqueeze(0)

    # Current context: prompt tokens and their positions
    # These are the known, verified tokens that form the context
    cur_x = prompt.clone()

    return gen_x, gen_pos_ids, cur_x, position_ids, attention_mask


def _build_blocks(gen_length: int, serial_num_blocks: int, slot_size: int, skip_len: int = 0):
    """Build the block schedule: divide gen_length into subblocks with slot-aligned boundaries.

    Serial blocks are processed one after another; inside a serial block all slots are processed in
    parallel. Each serial block is first emitted with its largest slot-multiple length, then the remainder is
    emitted as extra subblocks (a trailing subblock may be smaller than `slot_size`).

    Args:
        gen_length: total number of tokens to generate.
        serial_num_blocks: desired number of serial blocks (`< 1` is treated as 1; the effective value may
            be reduced to 1 when the block length would be 0).
        slot_size: desired slot size; it is reduced to `min(slot_size, block_length)`.
        skip_len: number of leading tokens not covered by the schedule (e.g. masks already placed inside
            the prompt); the schedule starts at `skip_len`.

    Returns:
        `(subblocks, slot_size, serial_num_blocks)` where `subblocks` is a list of
        `{"start", "end", "slot_size"}` dicts (half-open ranges over the generation axis) and the last two
        values are the effective `slot_size` and `serial_num_blocks` actually used.
        When `gen_length - skip_len` is 0 the computation of `block_length` divides by zero.
    """
    num_blocks = max(serial_num_blocks, 1)
    gen_length = gen_length - skip_len
    block_length = gen_length // num_blocks  # Length of each serial block
    if block_length == 0:
        block_length = gen_length
        serial_num_blocks = 1
    slot_size = min(slot_size, block_length)
    aligned_len = (block_length // slot_size) * slot_size  # block_real_len

    subblocks = []
    for serial_num_block in range(serial_num_blocks):
        full_block_start = skip_len + serial_num_block * block_length
        full_block_end = full_block_start + aligned_len
        subblocks.append(
            {
                "start": full_block_start,
                "end": full_block_end,
                "slot_size": slot_size,
            }
        )
        if (maybe_slot_size := block_length % slot_size) > 0:
            if (serial_num_block == serial_num_blocks - 1) and (full_block_end + maybe_slot_size < gen_length):
                maybe_slot_size = gen_length - full_block_end
            while maybe_slot_size >= slot_size:
                subblocks.append(
                    {
                        "start": full_block_end,
                        "end": full_block_end + slot_size * (maybe_slot_size // slot_size),
                        "slot_size": slot_size,
                    }
                )
                full_block_end = full_block_end + slot_size * (maybe_slot_size // slot_size)
                maybe_slot_size = maybe_slot_size - slot_size * (maybe_slot_size // slot_size)
                if maybe_slot_size == 0:
                    break
            else:
                subblocks.append(
                    {
                        "start": full_block_end,
                        "end": full_block_end + maybe_slot_size,
                        "slot_size": maybe_slot_size,
                    }
                )
    return subblocks, slot_size, serial_num_blocks


def add_gumbel_noise(
    logits: torch.Tensor,
    temperature: float,
) -> torch.FloatTensor:
    """
    Apply Gumbel noise to logits for sampling from categorical distributions.

    The Gumbel-Max trick provides a way to sample from a categorical distribution
    parameterized by logits. This implementation follows the approach from
    arXiv:2409.02908 for MDM (Masked Diffusion Model).

    Key properties:
    - Temperature == 0 makes no sampling
    - Using float64 precision improves numerical stability for Gumbel sampling

    Args:
        logits: Raw model outputs of shape (batch_size, seq_len, vocab_size)
        temperature: Sampling temperature

    Returns:
        Noised logits with the same shape as input.
        `temperature == 0` returns `logits` unchanged (the object itself). Otherwise the computation is done
        in `float64` (`float32` if the framework cannot cast to `float64`) and returns
        `exp(logits) / (-log(u)) ** temperature` with `u ~ Uniform(0, 1)`; i.e. unnormalized probabilities
        weighted by the U-shaped noise. Downstream `argmax` over such values is equivalent to sampling from
        `softmax(logits)` with temperature `temperature`. Uses the global `torch.rand` generator.
    """
    if temperature == 0:
        return logits
    try:
        logits = logits.to(torch.float64)
    except TypeError:
        logits = logits.to(torch.float32)  # in case framework cannot work with float64
    # Sample uniform random values in (0, 1)
    noise = torch.rand_like(logits, dtype=logits.dtype)
    # Apply Gumbel noise: -log(-log(u)) where u ~ Uniform(0,1)
    # Simplified form: (-log(noise)) ** temperature
    gumbel_noise = (-torch.log(noise)) ** temperature
    # Convert back to probability space and normalize by Gumbel noise
    return logits.exp() / gumbel_noise


def suppress_token(
    logits: torch.FloatTensor, original_positions: torch.Tensor, position_limitation: torch.Tensor, token_id: int
):
    """Forbid `token_id` at the selected positions by lowering its logit to the position-wise minimum.

    Used to prevent EOS inside the prompt region (fill-in-the-prefix / fill-in-the-middle).

    Args:
        logits: `(batch_size, n, vocab_size)` logits (modified in place).
        original_positions: `(batch_size, n)` position of every logit row (broadcastable to `logits`).
        position_limitation: scalar or broadcastable tensor; rows with
            `original_positions <= position_limitation` are affected.
        token_id: token whose logit is suppressed at the affected rows.

    Returns:
        The same `logits` tensor with `logits[..., token_id]` set to `logits.min(dim=-1).values` at the
        affected rows; other logits are untouched.
    """
    positions_to_suppress = original_positions.le(position_limitation)
    if positions_to_suppress.any():
        new_logit_values = logits.min(dim=-1).values
        logits[:, :, token_id][positions_to_suppress] = new_logit_values[positions_to_suppress]

    return logits


def _accept_verified_prefix(
    chosen_slots: torch.Tensor,
    chosen_pos: torch.Tensor,
    chosen_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    cur_x: torch.Tensor,
    cur_pos: torch.Tensor,
    cur_attn: torch.Tensor,
    past_key_values: DiffusionDynamicCache,
    flat_predicted: torch.Tensor,
    flat_predicted_pos: torch.Tensor,
    slot_size: int,
    total_slots: int,
    token_threshold: float,
    eos_token_id: int,
    mask_id: int,
    device: torch.device,
    stopping_criteria: StoppingCriteriaList,
    logits_processor: LogitsProcessorList,
    ignore_attn_processing: bool,
):
    """Attempt to accept full slots based on verification probabilities.

    Phase A of the slotted loop: given the draft/verified tokens of the selected slots, accept the longest
    prefix of tokens whose probability exceeds `token_threshold` (the first token of every slot is always
    accepted), stop at the first EOS or at a triggered stopping criterion, append the accepted tokens to the
    context and crop the KV cache to the new context length.

    Args:
        chosen_slots: `(num_chosen, slot_size)` candidate tokens (row 0 of the draft argmax).
        chosen_pos: `(num_chosen, slot_size)` positions of those tokens.
        chosen_probs: `(num_chosen, slot_size)` acceptance probabilities; column 0 holds the draft probability
            of the first token, the other columns the AR verification probabilities.
        topk_indices: `(num_chosen,)` indices of the chosen slots inside the current block.
        cur_x: `(1, context_len)` accepted context.
        cur_pos: `(1, context_len)` positions of the accepted context.
        cur_attn: `(1, context_len)` attention values of the accepted context.
        past_key_values: cache containing the context; cropped to the new context length when tokens are
            accepted.
        flat_predicted: `(1, num_slots * slot_size)` full flat draft block; accepted tokens are read from it.
        flat_predicted_pos: `(1, num_slots * slot_size)` flat positions of the draft block.
        slot_size: tokens per slot.
        total_slots: number of slots in the current block.
        token_threshold: minimum probability for a token to be accepted.
        eos_token_id: token id that stops acceptance.
        mask_id: id of the mask token (used to mask rejected tokens when the stopping criteria are called).
        device: device of the created index tensors.
        stopping_criteria: called with `(candidates, None, new_token_length=slot_size)` per slot row; a
            positive result stops acceptance at that slot.
        logits_processor: accepted for interface compatibility; not used.
        ignore_attn_processing: when `True` the attention values are not extended.

    Returns:
        `None` if nothing can be accepted (`prefix_len == 0`, unreachable while `num_chosen >= 1`), otherwise
        a dict with keys `cur_x`, `cur_pos`, `cur_attn`, `past_key_values`, `sum_TPF_add`, `forward_count_add`,
        `eos_found`, `topk_indices` (remaining chosen slot indices), `prefix_slot_tag` (`True` when tokens were
        accepted) and `indices_to_remove` (indices of slots to drop from the block).
    """

    # =====================================================================
    # TOKEN-LEVEL ACCEPTANCE: Determine which tokens to keep
    # =====================================================================
    # Token-level acceptance based on confidence threshold
    # Only tokens with probability above threshold are accepted
    prob_mask = chosen_probs > token_threshold
    # CRITICAL: Always accept first token in each slot
    # The first token is used as reference for slot confidence, so it must be accepted
    prob_mask[:, 0] = True  # always accept first token of each slot
    # Always accept extra tokens at this stage
    # Cumulative product creates mask: zeroes after first zero seen
    # This implements early stopping: once a token is rejected, all subsequent
    # tokens in that block are also rejected
    # Example: [1, 1, 0, 1] -> [1, 1, 0, 0] - tokens 3+ are rejected if token 2 is rejected

    # Determine how many tokens can be accepted across all slots
    flat_acceptance = torch.cumprod(prob_mask.int().reshape(1, -1), dim=-1)
    prefix_len = torch.sum(flat_acceptance, dim=-1)
    flat_chosen = chosen_slots.reshape(1, -1)
    # Extract confidently accepted tokens
    confident_prefix_tokens = flat_chosen[:, :prefix_len]
    prefix_slot_tag = False  # Flag for prefix slots that were accepted
    sum_TPF_add = 0.0
    forward_count_add = 0
    eos_flag = False

    if prefix_len == 0:
        return None  # almost impossible because first tokens accepted

    # =====================================================================
    # HANDLE ACCEPTED TOKENS: Update context and KV cache
    # =====================================================================
    # Check if EOS token is in the accepted prefix
    is_eos_in_prefix = confident_prefix_tokens.squeeze(0) == eos_token_id
    eos_found_flag = torch.any(is_eos_in_prefix)

    is_early_stopping = stopping_criteria(
        # One row per chosen slot: [current context | slot tokens with rejected ones masked].
        torch.hstack(
            (
                cur_x.expand((chosen_slots.shape[0], -1)),
                torch.where(torch.cumprod(prob_mask.int(), dim=-1).bool(), chosen_slots, mask_id),
            )
        ),
        None,
        new_token_length=chosen_slots.shape[1],
    )
    early_stopping_flag = torch.any(is_early_stopping)

    remain_indices = []
    indices_to_remove = set()
    eos_slot_pos = len(topk_indices)
    early_stopping_slot_pos = len(topk_indices)
    if eos_found_flag:
        # =====================================================================
        # EOS HANDLING: Stop generation when end-of-sequence is found
        # =====================================================================
        # Find position of first EOS token in accepted prefix
        # torch.argmax returns the first (leftmost) index where condition is true
        first_eos_pos_tensor = torch.argmax(is_eos_in_prefix.int())

        # Calculate slot and position within slot for EOS
        # Number of slots up to and including EOS (1-based) and the offset of EOS inside its slot
        eos_slot_pos = first_eos_pos_tensor // slot_size + 1
        eos_token_pos = first_eos_pos_tensor - (first_eos_pos_tensor // slot_size) * slot_size

    if early_stopping_flag:
        # Number (1-based) of the slot at which the criterion first triggered
        early_stopping_slot_pos = torch.argmax(is_early_stopping.int()).item() + 1

    if eos_found_flag or early_stopping_flag:
        # Stop at the earliest of EOS and early stopping
        remain_slot_pos = min(early_stopping_slot_pos, eos_slot_pos)
        eos_slot: int = topk_indices[remain_slot_pos - 1].item()
        # Keep slots up to and including the EOS slot
        remain_indices.extend(topk_indices[:remain_slot_pos].tolist())
        topk_indices = torch.tensor([], device=device)
        eos_flag = True

        # Mark all slots after EOS for removal
        indices_after_eos = list(range(eos_slot, total_slots))
        indices_to_remove.update(indices_after_eos)

    elif (prefix_len // slot_size) > 0:
        # =====================================================================
        # FULL SLOT ACCEPTANCE: All tokens in slot accepted
        # =====================================================================
        # Fully filled slot count:
        # Integer division tells us how many complete slots were accepted
        num_prefix_slots = prefix_len // slot_size
        remain_indices.extend(topk_indices[:num_prefix_slots].tolist())

        # Remove accepted slots from further processing
        topk_indices = topk_indices[num_prefix_slots:]

    if len(remain_indices) > 0:
        indices_to_remove.update(remain_indices)

        # =====================================================================
        # EXTRACT TOKEN INDICES: Get positions of accepted tokens
        # =====================================================================
        token_indices = []

        # Token ranges read from the flat draft block: full slots, the last one cut after EOS if present
        for i_idx, b_idx in enumerate(remain_indices):
            start_index = b_idx * slot_size

            current_slot_len = slot_size
            # If EOS exists and this is the last slot, then adjust the length.
            if eos_found_flag and i_idx == len(remain_indices) - 1:
                current_slot_len = eos_token_pos + 1

            end_index = start_index + current_slot_len
            block_range = torch.arange(start_index, end_index, dtype=torch.long, device=device)

            token_indices.append(block_range)

        full_token_indices = torch.cat(token_indices)

        # =====================================================================
        # UPDATE CONTEXT: Append accepted tokens to current context
        # =====================================================================
        # Append accepted tokens to current context
        # These tokens are now verified and will not change
        cur_x = torch.cat((cur_x, flat_predicted[:, full_token_indices]), dim=1)
        cur_pos = torch.cat((cur_pos, flat_predicted_pos[:, full_token_indices]), dim=1)
        if not ignore_attn_processing:
            cur_attn = torch.cat((cur_attn, torch.ones_like(flat_predicted_pos[:, full_token_indices])), dim=1)

        # Update KV cache (crop to current context size)
        if past_key_values.get_seq_length() > cur_x.shape[1]:
            # The KV cache will now contain all tokens up to cur_x
            past_key_values.crop(-(past_key_values.get_seq_length() - cur_x.shape[1]))

        # Verify KV cache is properly synchronized
        assert cur_x.shape[-1] == past_key_values.get_seq_length()

        prefix_slot_tag = True

        # Update TPF (tokens per forward) metric
        # This measures generation efficiency: more tokens per forward = better
        # The division by 2 accounts for the draft+verification forward passes
        sum_TPF_add = slot_size * len(remain_indices) / 2
        forward_count_add = 1

    return {
        "cur_x": cur_x,
        "cur_pos": cur_pos,
        "cur_attn": cur_attn,
        "past_key_values": past_key_values,
        "sum_TPF_add": sum_TPF_add,
        "forward_count_add": forward_count_add,
        "eos_found": eos_flag,
        "topk_indices": topk_indices,
        "prefix_slot_tag": prefix_slot_tag,
        "indices_to_remove": indices_to_remove,
    }


def _speculative_refinement(
    current_slots: torch.LongTensor,
    chosen_pos: torch.Tensor,
    chosen_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    cur_x: torch.LongTensor,
    cur_attn: torch.Tensor,
    past_key_values: DiffusionDynamicCache,
    slot_size: int,
    counts_slot: int,
    token_threshold: float,
    eos_token_id: int,
    mask_id: int,
    repetition_penalty: float,
    model: Callable,
    device: torch.device,
    batch_size: int,
    position_limitation: torch.Tensor,
    stopping_criteria: StoppingCriteriaList,
    logits_processor: LogitsProcessorList,
    ignore_attn_processing: bool,
):
    """Iteratively refine tokens not accepted in the first verification pass.

    Phase B of the slotted loop. The cache is expanded to one row per chosen slot; on every iteration the
    still-unverified tail of each slot is drafted (masks are filled in a `use_cache=False` pass) and then
    verified in a single cache-updating pass; tokens above `token_threshold` are accepted with the same
    prefix (early-stop) rule as in `_accept_verified_prefix`, at least one new token per slot is guaranteed.
    On EOS or a triggered stopping criterion the slots are truncated. Afterwards the cache is cropped to the
    accepted context and only the row 0 keys/values of the verified tokens of the last `slot_size` positions
    are written back (the not yet verified last token of a slot is dropped), so that the cache length always
    stays equal to the context length.

    Args:
        current_slots: `(num_chosen, slot_size)` draft tokens of the chosen slots (modified in place during
            drafting).
        chosen_pos: `(num_chosen, slot_size)` positions of those tokens.
        chosen_probs: `(num_chosen, slot_size)` probabilities from the first verification pass.
        topk_indices: `(num_chosen,)` indices of the chosen slots inside the block (possibly truncated).
        cur_x: `(1, context_len)` accepted context.
        cur_attn: `(1, context_len)` attention values of the accepted context.
        past_key_values: cache of the accepted context; expanded, updated and cropped in place.
        slot_size: tokens per slot.
        counts_slot: number of chosen slots (number of cache rows after expansion).
        token_threshold: minimum probability for a token to be accepted.
        eos_token_id: token id that stops generation.
        mask_id: id of the mask token used while drafting.
        repetition_penalty: HF repetition penalty applied in verification.
        model: callable (model or compiled wrapper) used for the draft and verification passes.
        device: device of the created index tensors.
        batch_size: leading dimension used to reshape the kept tokens.
        position_limitation: positions at or below which EOS is suppressed while drafting.
        stopping_criteria: called per slot row; a positive result stops generation at that slot.
        logits_processor: accepted for interface compatibility; not used.
        ignore_attn_processing: when `True` the attention values are not expanded and no mask is passed.

    Returns:
        dict with keys `kept_tokens` `(batch_size, n_kept)`, `kept_pos_ids` `(batch_size, n_kept)` (tokens up to
        and including the first EOS, or all slot tokens), `past_key_values` (cropped cache holding the
        context), `sum_TPF_add`, `forward_count_add`, `eos_found` (bool), `first_eos_slot_idx` (slot row at
        which generation stopped, `current_slots.shape[0]` if it did not) and `topk_indices` (truncated slot
        indices).
    """
    # Prepare state
    # Token-level acceptance based on confidence threshold
    # Only tokens with probability above threshold are accepted
    prob_mask = chosen_probs > token_threshold
    # The first token is used as reference for slot confidence, so it must be accepted
    prob_mask[:, 0] = True  # always accept first token of each slot
    # Cumulative product creates mask: zeroes after first zero seen
    # This implements early stopping: once a token is rejected, all subsequent
    # tokens in that block are also rejected
    # Example: [1, 1, 0, 1] -> [1, 1, 0, 0] - tokens 3+ are rejected if token 2 is rejected
    acceptance_mask = torch.cumprod(prob_mask.int(), dim=-1)

    # Clone slots for iterative refinement
    # These are the slots that were not accepted in the prefix phase
    accepted_prefix_len: int = 0
    eos_found = False
    first_eos_slot_idx: int = -1

    # Expand KV cache for parallel slot processing
    if past_key_values is not None and counts_slot > 1:
        # Repeat KV cache for each slot to enable parallel processing
        # This allows us to verify multiple slots simultaneously
        # (reduced back to a single row at the end of the function)
        past_key_values.batch_repeat_interleave(counts_slot)
        if not ignore_attn_processing:
            cur_attn = cur_attn.expand((counts_slot, -1))

    # =====================================================================
    # ITERATIVE REFINEMENT: Speculative decoding with verification
    # =====================================================================
    # Each iteration verifies and potentially accepts more tokens
    # This implements the "speculative" aspect - predicting multiple tokens
    # then verifying them efficiently using KV cache
    for loop_iter in range(slot_size):  # noqa: B007
        if acceptance_mask.all():
            loop_iter = loop_iter - 1  # iteration not started so we don't count it inside TPF
            break  # All tokens accepted, exit loop

        # =====================================================================
        # DRAFT PHASE: Model predicts masked tokens
        # =====================================================================
        # Prepare masked input for model
        remaining = accepted_prefix_len
        input_tokens = current_slots[:, remaining:]
        input_pos = chosen_pos[:, remaining:]

        cur_tags = acceptance_mask[:, remaining:]
        # --- Draft: mask unverified tokens and predict ---
        # Mask unverified tokens with mask_id (they will be predicted by model)
        # Only tokens with acceptance_mask == 0 need prediction (those not yet accepted)
        masked_input = torch.where(cur_tags.bool(), input_tokens, mask_id)

        # Prediction phase: model predicts masked tokens
        # NOTE: use_cache=False is critical here because:
        # 1. We're processing only a subset of tokens (from accepted_prefix_len onwards)
        # 2. The KV cache already contains the full context up to accepted_prefix_len
        # 3. If we used cache here, it would append to the cache incorrectly
        # 4. We need fresh logits for the draft tokens without affecting the main cache
        # 5. The verification phase (next) will properly update the cache with use_cache=True
        draft_outputs = model(
            input_ids=masked_input,
            position_ids=input_pos,
            attention_mask=torch.hstack(
                (
                    cur_attn,
                    torch.ones(
                        (masked_input.shape[0], accepted_prefix_len),
                        dtype=masked_input.dtype,
                        device=masked_input.device,
                    ),
                    torch.ones_like(masked_input),
                )
            )
            if not ignore_attn_processing
            else None,
            past_key_values=past_key_values,
            use_cache=False,
            logits_to_keep=masked_input.shape[1],  # Calculate logits for the generated portion only
        )
        # restore length of KV cache after drafting
        past_key_values.crop(-draft_outputs.logits.shape[1])
        draft_logits = suppress_token(draft_outputs.logits, input_pos, position_limitation, eos_token_id)
        proposed = torch.argmax(draft_logits, dim=-1)

        # Update tokens with draft predictions where still masked
        input_tokens = torch.where(cur_tags.bool(), input_tokens, proposed)
        current_slots[:, remaining:] = input_tokens

        # =====================================================================
        # VERIFICATION PHASE: Compute true probabilities for proposed tokens
        # =====================================================================
        # After draft phase, we have predictions for all remaining tokens
        # Now we verify these predictions with a single forward pass
        verify_probs, verify_outputs = _verify_and_update_probs(
            model=model,
            input_ids=input_tokens,
            position_ids=input_pos,
            attention_mask=torch.hstack(
                (
                    cur_attn,
                    torch.ones(
                        (masked_input.shape[0], accepted_prefix_len),
                        dtype=masked_input.dtype,
                        device=masked_input.device,
                    ),
                    torch.ones_like(input_tokens),
                )
            )
            if not ignore_attn_processing
            else None,
            past_key_values=past_key_values,
            cur_x=cur_x,
            temperature=1,
            repetition_penalty=repetition_penalty,
        )

        # Update acceptance mask based on token_threshold
        new_prob_mask = verify_probs > token_threshold

        # Keep at least one token per slot (first token must always be accepted)
        # This ensures we make progress even if draft is poor
        keep_first = pad(acceptance_mask[:, remaining:], (1, 0), value=1)[:, :-1]
        new_prob_mask[keep_first.bool()] = True

        # Update cumulative tags (early stopping after first rejection)
        # Once a token is rejected, all subsequent tokens in that block are also rejected
        # (keep_first above forces the first unverified token of each slot to be accepted)
        new_tags = torch.cumprod(new_prob_mask.int(), dim=-1)
        acceptance_mask[:, remaining:] = new_tags

        # Check for EOS token in newly verified region
        newly_verified = acceptance_mask[:, remaining:].bool()
        eos_in_new = (current_slots[:, remaining:] == eos_token_id) & newly_verified

        early_stopping_in_new = stopping_criteria(
            torch.where(newly_verified, current_slots[:, remaining:], mask_id),
            None,
            new_token_length=current_slots[:, remaining:].shape[1],
        )
        first_eos_slot_idx = current_slots.shape[0]
        first_early_stopping_idx = current_slots.shape[0]
        if eos_in_new.any():
            first_eos_slot_idx = torch.where(torch.any(eos_in_new, dim=1))[0][0].item()
        if early_stopping_in_new.any():
            first_early_stopping_idx = torch.where(early_stopping_in_new)[0][0].item()

        if eos_in_new.any() or early_stopping_in_new.any():
            eos_found = True
            # Find first slot that contains EOS in newly verified region
            first_eos_slot_idx = int(min(first_early_stopping_idx, first_eos_slot_idx))

            # Truncate at EOS token to stop generation
            current_slots = current_slots[: first_eos_slot_idx + 1]
            acceptance_mask = acceptance_mask[: first_eos_slot_idx + 1]
            acceptance_mask[first_eos_slot_idx] = 1
            chosen_pos = chosen_pos[: first_eos_slot_idx + 1]
            topk_indices = topk_indices[: first_eos_slot_idx + 1]
            # Crop KV cache to exclude rejected slots
            if verify_outputs.past_key_values is not None:
                verify_outputs.past_key_values.batch_select_indices(torch.arange(first_eos_slot_idx + 1))

        # Advance accepted prefix length based on newly verified tokens
        cur_tags = acceptance_mask[:, remaining:]
        len_per_block = cur_tags.sum(dim=1)
        newly_accepted_len = len_per_block.min().item()
        if newly_accepted_len > 0:
            # Only advance if there are still unverified tokens
            # (unless everything is accepted, the last verified token is re-checked on the next iteration)
            add_len = newly_accepted_len if acceptance_mask.all() else newly_accepted_len - 1
            accepted_prefix_len += add_len

            # Update KV cache with new context
            past_key_values = verify_outputs.past_key_values
            if past_key_values is not None and past_key_values.get_seq_length() > (
                cur_x.shape[1] + accepted_prefix_len
            ):
                # make new length: cur_x.shape[1] + accepted_prefix_len
                past_key_values.crop(-(past_key_values.get_seq_length() - (cur_x.shape[1] + accepted_prefix_len)))

        if eos_found:
            break

    # =====================================================================
    # UPDATE METRICS: Track generation efficiency
    # =====================================================================
    # Update TPF (tokens per forward) metric for efficiency measurement
    # Higher TPF = more efficient generation (more tokens per model forward pass)
    # Formula: (tokens processed) / (forward passes * 2 + 2) approximates efficiency
    # The factor of 2 accounts for draft + verification forward passes
    # TPF accounting
    sum_TPF_add = (slot_size * counts_slot) / (loop_iter * 2 + 2)
    forward_count_add = 1

    # Extract AR KV cache for the last slot (most recent tokens)
    # This preserves context for subsequent iterations
    ar_kv_cache = tuple((lp[0][:, :, -slot_size:, :], lp[1][:, :, -slot_size:, :]) for lp in past_key_values)
    past_key_values.crop(-(past_key_values.get_seq_length() - cur_x.shape[1]))
    past_key_values.batch_select_indices(torch.tensor([0]).to(device))

    # Handle EOS in speculative slots
    eos_mask = current_slots == eos_token_id  # (k*cur_slot_size)
    # Create mask: keep all tokens up to and including first EOS
    # cumsum - mask gives us all positions before the first EOS
    # This ensures generation stops at the first EOS token
    keep_mask = (torch.cumsum(eos_mask.flatten().int(), dim=-1) - eos_mask.flatten().int()) == 0
    kept_tokens = current_slots.flatten()[keep_mask].reshape(batch_size, -1)
    kept_pos_ids = chosen_pos.flatten()[keep_mask].reshape(batch_size, -1)

    # Update KV cache with kept tokens
    # This ensures the cache contains only the accepted tokens
    if kept_tokens.numel() > 0:
        new_past = []
        for key, val in ar_kv_cache:
            num_heads = key.shape[1]
            head_dim = key.shape[3]
            flat_k = key.permute(1, 0, 2, 3).reshape(1, num_heads, -1, head_dim)
            flat_v = val.permute(1, 0, 2, 3).reshape(1, num_heads, -1, head_dim)
            new_past.append((flat_k[:, :, keep_mask, :], flat_v[:, :, keep_mask, :]))
        past_key_values.full_update(tuple(new_past))

    return {
        "kept_tokens": kept_tokens,
        "kept_pos_ids": kept_pos_ids,
        "past_key_values": past_key_values,
        "sum_TPF_add": sum_TPF_add,
        "forward_count_add": forward_count_add,
        "eos_found": eos_found,
        "first_eos_slot_idx": first_eos_slot_idx,
        "topk_indices": topk_indices,
    }


class Linear(nn.Module):
    """Linear noise schedule `alpha(t) = alpha_0 * (1 - (1 - eps) * t)` used by the diffusion process."""

    def __init__(self, alpha_0=1, eps=1e-3):
        super().__init__()
        self.eps = eps
        self.alpha_0 = alpha_0

    def forward(self, t):
        """Evaluate the schedule at time `t`.

        Args:
            t: scalar float or tensor of any shape (batch of diffusion times in `[0, 1]`).

        Returns:
            `(dalpha_t, alpha_t)`: `alpha_t = alpha_0 * (1 - (1 - eps) * t)` (same shape/dtype as `t`, or a
            float for float input) and `dalpha_t = -alpha_0 * (1 - eps)` (a constant float independent of `t`).
        """
        t = (1 - self.eps) * t
        alpha_t = self.alpha_0 * (1 - t)
        dalpha_t = -self.alpha_0 * (1 - self.eps)
        return dalpha_t, alpha_t


def top_k_top_p_filtering(
    logits: torch.Tensor, top_k: int = 0, top_p: float = 0.0, filter_value: float = -float("Inf"), dim: int = -1
):
    """Filter a distribution of logits using top-k/top-p (nucleus) filtering.
    Adapted from https://gist.github.com/thomwolf/1a5a29f6962089e871b94cbd09daf317

    Args:
      logits (Tensor): Tensor of logits
      top_k (int, optional): Number of top values to keep.
          Deactivated if k is 0. Defaults to 0.
      top_p (float, optional): Cumulative mass to retain.
          Deactivated if p = 0. Defaults to 0.0.
      filter_value (float, optional): Fill value to replace
          the entries removed by top-k/top-p filtering.
          Defaults to -float('Inf').
      dim (int, optional): Dimension of the filtering. Defaults to -1.

    Returns:
        logits: Tensor whose axis `dim` was filtered.

    The filtering is applied in place: entries removed by top-k / top-p are overwritten with `filter_value`
    and the same tensor (transposed back when `dim != -1`) is returned. At least one token always survives
    the top-p step. `top_k` and `top_p` are disabled at their defaults (`0` / `0.0`).
    """
    if dim != -1:
        logits = torch.transpose(logits, dim, -1)

    assert top_k < logits.size(dim)
    if top_k > 0:
        # Remove all tokens with a probability less than
        # the last token of the top-k
        values, _ = torch.topk(logits, k=top_k, dim=-1)
        to_remove_mask = logits < torch.min(values, dim=-1, keepdim=True)[0]  # min returns a tuple (values, indices)
        logits[to_remove_mask] = filter_value

    if top_p > 0.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        cum_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)

        sorted_indices_to_remove = cum_probs > top_p
        # Ensures at least one token is kept
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0

        mask_to_remove = torch.empty_like(sorted_indices_to_remove)
        mask_to_remove.scatter_(dim=-1, index=sorted_indices, src=sorted_indices_to_remove)
        logits[mask_to_remove] = filter_value

    if dim != -1:
        logits = torch.transpose(logits, dim, -1)

    return logits


def get_reverse_indices(indices: torch.Tensor) -> torch.Tensor:
    """
    indices: LongTensor of shape [B, N] representing permutations
    returns: LongTensor of shape [B, N] representing the inverse permutations

    For every row, `reverse[b, indices[b, i]] = i`, so `gather(x, 1, indices)` can be undone with
    `gather(y, 1, reverse)`.
    """
    B, N = indices.shape
    reverse_indices = torch.empty_like(indices)
    arange = torch.arange(N, device=indices.device).unsqueeze(0).expand(B, -1)
    reverse_indices.scatter_(1, indices, arange)
    return reverse_indices


class Zarya(PreTrainedModel, GenerationMixin):
    """HF-compatible model.

    A thin wrapper around an unmodified causal backbone (`config.backbone_class`, `Qwen3ForCausalLM` by
    default) that overrides only training (`forward`) and generation (`generate`, `generate_samples`,
    `generate_slotted`) logic. The backbone does the actual sequence modeling; this class adds diffusion
    masking, slot-based speculative generation and the loss combination.
    """

    config: ZaryaConfig
    config_class = ZaryaConfig
    generation_config: ZaryaGenerationConfig
    base_model_prefix = "backbone"
    prefix = "backbone"
    _skip_keys_device_placement = ["past_key_values"]
    # Flash Attention support
    _supports_flash_attn = True
    _supports_flash_attn_2 = True
    # SDPA support
    _supports_sdpa = True
    # Flex Attention support
    _supports_flex_attn = True
    _supports_cache_class = True
    _supports_quantized_cache = True
    _supports_static_cache = True
    supports_gradient_checkpointing = True
    _can_compile_fullgraph = True
    # This flag signal that the model can be used as an efficient backend in TGI and vLLM
    # In practice, it means that they support attention (mask) interface functions, fully pass the kwargs
    # through all modules up to the Attention layer, can slice logits with Tensor, and have a default TP plan
    _supports_attention_backend = True
    # These capability flags affect the generic `GenerationMixin` code paths; the custom generation loops in
    # this file always use `DiffusionDynamicCache` with `crop` / `batch_select_indices`.
    _can_record_outputs = {
        "hidden_states": GradientCheckpointingLayer,
        "attentions": nn.Module,
    }

    def __init__(self, config: ZaryaConfig):
        """Build the model: default generation config, backbone and the diffusion schedule.

        Args:
            config: `ZaryaConfig`; `config.backbone_class` names the class inside `transformers.models` that is
                instantiated as the backbone and receives this config as is.

        Returns:
            None.
        """
        super().__init__(config)
        self.config: ZaryaConfig = config
        self.generation_config._from_model_config = False
        try:
            self.generation_config = ZaryaGenerationConfig.from_pretrained(
                self.name_or_path, **self.generation_config.to_dict()
            )
        except OSError:
            self.generation_config = ZaryaGenerationConfig.from_model_config(config)
        self.backbone: PreTrainedModel = getattr(transformers.models, self.config.backbone_class)(config)
        self.alpha_0 = config.alpha_0
        self.noise = Linear(self.alpha_0, config.noise_eps)
        self.vocab_size = config.vocab_size
        self.neg_infinity = -torch.inf
        self.time_conditioning = config.time_conditioning
        self.sampling_eps = config.sampling_eps
        self.T = config.T
        self.noise_sigma_max = -torch.log1p(-(1 - self.sampling_eps) * torch.tensor(1.0))  # hack for mdlm imitation
        # for generation_config.T=0 use auto_unmask -> num_steps will be 4 times less than masked tokens count:
        self.auto_unmask = 4
        # Current submodel should register its tied weights
        try:  # noqa: SIM105
            self.all_tied_weights_keys = self.get_expanded_tied_weights_keys(all_submodels=True)  # False
        except AttributeError:
            pass

    def get_input_embeddings(self) -> nn.Module:
        """Return the input embedding module of the backbone (e.g. `backbone.model.embed_tokens`)."""
        return self.backbone.get_input_embeddings()

    def set_input_embeddings(self, value: nn.Module):
        """Replace the input embedding module of the backbone.

        Args:
            value: new `nn.Module` used by the backbone as its token embedding table.
        """
        self.backbone.set_input_embeddings(value)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: Optional[Union[str, os.PathLike]],
        *model_args,
        config: Optional[Union[PretrainedConfig, str, os.PathLike]] = None,
        cache_dir: Optional[Union[str, os.PathLike]] = None,
        ignore_mismatched_sizes: bool = False,
        force_download: bool = False,
        local_files_only: bool = False,
        token: Optional[Union[str, bool]] = None,
        revision: str = "main",
        use_safetensors: bool | None = None,
        weights_only: bool = True,
        fusion_config: dict[str, bool | dict[str, Any]] | None = None,
        disable_mmap: bool | None = None,
        **kwargs,
    ):
        """Load a `Zarya` model like `PreTrainedModel.from_pretrained`, with a custom generation config.

        The model is set in evaluation mode by default using `model.eval()` (Dropout modules are deactivated). To train
        the model, you should first set it back in training mode with `model.train()`.

        The warning *Weights from XXX not initialized from pretrained model* means that the weights of XXX do not come
        pretrained with the rest of the model. It is up to you to train those weights with a downstream fine-tuning
        task.

        The warning *Weights from XXX not used in YYY* means that the layer XXX is not used by YYY, therefore those
        weights are discarded.

        Parameters:
            pretrained_model_name_or_path (`str` or `os.PathLike`, *optional*):
                Can be either:

                    - A string, the *model id* of a pretrained model hosted inside a model repo on huggingface.co.
                    - A path to a *directory* containing model weights saved using
                      [`~PreTrainedModel.save_pretrained`], e.g., `./my_model_directory/`. Directories saved with
                      `save_pretrained(..., distributed_checkpoint=True)` are detected and loaded with distributed
                      checkpointing (DCP), preserving the model's current mesh and placements. This requires
                      `torch>=2.7` and loads strictly: every model key must be present in the checkpoint.
                    - `None` if you are both providing the configuration and state dictionary (resp. with keyword
                      arguments `config` and `state_dict`).
            model_args (sequence of positional arguments, *optional*):
                All remaining positional arguments will be passed to the underlying model's `__init__` method.
            config (`Union[PreTrainedConfig, str, os.PathLike]`, *optional*):
                Can be either:

                    - an instance of a class derived from [`PreTrainedConfig`],
                    - a string or path valid as input to [`~PreTrainedConfig.from_pretrained`].

                Configuration for the model to use instead of an automatically loaded configuration. Configuration can
                be automatically loaded when:

                    - The model is a model provided by the library (loaded with the *model id* string of a pretrained
                      model).
                    - The model was saved using [`~PreTrainedModel.save_pretrained`] and is reloaded by supplying the
                      save directory.
                    - The model is loaded by supplying a local directory as `pretrained_model_name_or_path` and a
                      configuration JSON file named *config.json* is found in the directory.
            cache_dir (`Union[str, os.PathLike]`, *optional*):
                Path to a directory in which a downloaded pretrained model configuration should be cached if the
                standard cache should not be used.
            ignore_mismatched_sizes (`bool`, *optional*, defaults to `False`):
                Whether or not to raise an error if some of the weights from the checkpoint do not have the same size
                as the weights of the model (if for instance, you are instantiating a model with 10 labels from a
                checkpoint with 3 labels).
            force_download (`bool`, *optional*, defaults to `False`):
                Whether or not to force the (re-)download of the model weights and configuration files, overriding the
                cached versions if they exist.
            local_files_only(`bool`, *optional*, defaults to `False`):
                Whether or not to only look at local files (i.e., do not try to download the model).
            token (`str` or `bool`, *optional*):
                The token to use as HTTP bearer authorization for remote files. If `True`, or not specified, will use
                the token generated when running `hf auth login` (stored in `~/.huggingface`).
            revision (`str`, *optional*, defaults to `"main"`):
                The specific model version to use. It can be a branch name, a tag name, or a commit id, since we use a
                git-based system for storing models and other artifacts on huggingface.co, so `revision` can be any
                identifier allowed by git.

                <Tip>

                To test a pull request you made on the Hub, you can pass `revision="refs/pr/<pr_number>"`.

                </Tip>
            use_safetensors (`bool`, *optional*, defaults to `None`):
                Whether or not to use `safetensors` checkpoints. Defaults to `None`. If not specified and `safetensors`
                is not installed, it will be set to `False`.
            weights_only (`bool`, *optional*, defaults to `True`):
                Indicates whether unpickler should be restricted to loading only tensors, primitive types,
                dictionaries and any types added via torch.serialization.add_safe_globals().
                When set to False, we can load wrapper tensor subclass weights.
            disable_mmap (`bool`, *optional*):
                Whether to disable memory mapping when loading safetensors checkpoints. When `None` (default),
                it is auto-detected to `True` when the checkpoint lives on an `hf-mount` FUSE filesystem
                (used by HF Spaces/Endpoints), where mmap + parallel page-faults can deadlock. When `True`,
                files are read fully into memory and parsed with `safetensors.torch.load`. When `False`, the
                default memory-mapped loader is always used.
            fusion_config (`dict[str, bool | dict[str, Any]]`, *optional*):
                Optional fusion configuration applied before model instantiation. Each key enables a fusion family and
                its value can either be `True` to enable that fusion with default options or a dictionary of
                family-specific options. For example, `{"patch_embeddings": True}` enables patch embedding fusion.
                This should only be used as an inference optimization, as it can slightly change outputs. If omitted,
                `from_pretrained()` falls back to `config.fusion_config` when available. Refer to the fusion mapping
                guide in `docs/source/en/fusion_mapping.md` for more details.
            kwargs (remaining dictionary of keyword arguments, *optional*):
                any other parent argument; additionally `output_loading_info` (return `(model, info)`),
                `proxies` and `subfolder` are forwarded to the generation-config loading step.

        Returns:
            The loaded `Zarya` instance, or `(model, loading_info)` when `output_loading_info=True`.
            After the parent loads the model, `_can_record_outputs` is taken from the backbone and the
            generation config is replaced by `ZaryaGenerationConfig.from_pretrained(...)` merged with the
            already loaded attributes, so the custom generation fields survive loading.
        """
        _model = super().from_pretrained(
            pretrained_model_name_or_path,
            *model_args,
            config=config,
            cache_dir=cache_dir,
            ignore_mismatched_sizes=ignore_mismatched_sizes,
            force_download=force_download,
            local_files_only=local_files_only,
            token=token,
            revision=revision,
            use_safetensors=use_safetensors,
            weights_only=weights_only,
            fusion_config=fusion_config,
            disable_mmap=disable_mmap,
            **kwargs,
        )
        # NOTE(Lin): we need to override the generation config
        # because the generation config loaded in `from_pretrained`
        # does not include all the attributes of ZaryaGenerationConfig
        output_loading_info = kwargs.pop("output_loading_info", False)
        if output_loading_info:
            _model, loading_info = _model
        proxies = kwargs.pop("proxies", None)
        subfolder = kwargs.pop("subfolder", "")
        from_auto_class = kwargs.pop("_from_auto", False)
        from_pipeline = kwargs.pop("_from_pipeline", None)
        _model._can_record_outputs = _model.backbone._can_record_outputs
        _model.generation_config._from_model_config = False
        _model.generation_config = ZaryaGenerationConfig.from_pretrained(
            pretrained_model_name_or_path,
            cache_dir=cache_dir,
            force_download=force_download,
            local_files_only=local_files_only,
            token=token,
            revision=revision,
            proxies=proxies,
            subfolder=subfolder,
            _from_auto=from_auto_class,
            _from_pipeline=from_pipeline,
            **{**kwargs, **vars(_model.generation_config)},
        )
        if output_loading_info:
            return _model, loading_info
        return _model

    def _tokens_unmasked_per_step(
        self,
        num_steps: int,
        remaining_tokens: Union[int, torch.Tensor],
        diffusion_phase_only: bool = False,
        ignore_noise_schedule: bool = False,
    ) -> tuple[list, list]:
        """Plan how many tokens to unmask at each generation step.

        Args:
            num_steps: number of steps; `dt = 1 / num_steps` is the time step of the noise schedule.
            remaining_tokens: number of still masked tokens.
            diffusion_phase_only: if `True`, the tokens left over after the loop are appended as one extra
                step (the whole remainder is unmasked at once).
            ignore_noise_schedule: if `True`, the noise schedule is not used: `floor(alpha_0 * remaining)`
                tokens are spread evenly over `num_steps` steps (zeros are dropped).

        Returns:
            `(num_tokens_to_unmask, timestep_of_unmask)`: two equally long lists of `int`s / `float`s.
            With the noise schedule (default) every step `t` in `linspace(1, dt, num_steps)` samples
            `n ~ Binomial(remaining, unmask_probs_coef * (alpha(t - dt) - alpha(t)) / (1 - alpha(t)))`; `n` is
            recorded (and subtracted from the remainder) when `0 < n < remaining`. After the loop the remainder
            is appended as a final step when `diffusion_phase_only=True` (or when `alpha_0 == 1`). Timesteps
            are recorded for information only.
        """
        dt = 1 / num_steps
        if ignore_noise_schedule:
            base = int(remaining_tokens * self.alpha_0) // num_steps
            remainder = int(remaining_tokens * self.alpha_0) % num_steps
            num_transfer_tokens = torch.zeros(1, num_steps, device=self.device, dtype=torch.int64) + base
            num_transfer_tokens[0, :remainder] += 1
            num_tokens_to_unmask = num_transfer_tokens[num_transfer_tokens.nonzero(as_tuple=True)].tolist()
            timestep_of_unmask = [t.item() for t in torch.linspace(start=1, end=dt, steps=num_steps)][
                : len(num_tokens_to_unmask)
            ]
        else:
            num_tokens_to_unmask = []
            timestep_of_unmask = []
            for t in torch.linspace(start=1, end=dt, steps=num_steps, device=self.device):
                _, alpha_t = self.noise(t)
                _, alpha_s = self.noise(t - dt)
                probs = self.generation_config.unmask_probs_coef * (alpha_s - alpha_t) / (1 - alpha_t)
                distribution = Binomial(total_count=remaining_tokens, probs=probs)
                n_unmask = distribution.sample()

                if n_unmask != 0 and remaining_tokens > n_unmask:
                    n_unmask = n_unmask.int()
                    num_tokens_to_unmask.append(n_unmask.item())
                    timestep_of_unmask.append(t.item())
                    remaining_tokens -= n_unmask
            if (remaining_tokens != 0 and self.alpha_0 == 1) or diffusion_phase_only:
                num_tokens_to_unmask.append(int(remaining_tokens))
                timestep_of_unmask.append(t.item())
        return num_tokens_to_unmask, timestep_of_unmask

    def q_xt(self, x: torch.LongTensor, p_mask: torch.FloatTensor):
        """Computes the noisy sample xt.

        Args:
          x: int torch.Tensor with shape (batch_size,
              diffusion_model_input_length), input.
          p_mask: float torch.Tensor with shape (batch_size, 1).

        Returns:
            `xt` of the same shape as `x`: `mask_token_id` at the positions selected for masking and the
            original token elsewhere. With `config.grouped_noise=False` each position is masked independently
            with probability `p_mask` (`rand(x.shape) < p_mask`). With `config.grouped_noise=True` the mask
            positions are chosen in groups (special tokens are never masked):
            the number to mask is `ceil(p_mask * n_nonspecial)`, then remaining positions are filled in order
            by the steps labeled below (prefix-completion/FIS, then FIP, then FIM-style spans, then uniform
            random positions), each step filling as much of the remaining budget as it can. Only positions that
            still hold a non-special token are ever masked. Uses the global RNG.
        """
        special_tokens = torch.tensor(
            [self.config.pad_token_id, self.config.bos_token_id, self.config.eos_token_id],
            dtype=x.dtype,
            device=x.device,
        )
        if self.config.grouped_noise:
            move_indices = torch.full(x.shape, fill_value=False, dtype=torch.bool, device=x.device)
            num_tokens = torch.isin(
                x,
                special_tokens,
                invert=True,
            ).sum(-1)
            num_tokens_to_mask = (p_mask.squeeze(-1) * num_tokens).ceil().to(dtype=num_tokens.dtype, device=x.device)

            # `span_length` = maximal length of a single masked group at this step
            span_length = torch.minimum(
                num_tokens_to_mask,
                torch.full_like(num_tokens_to_mask, self.config.max_span_length),  # "expanded" constant
            )
            # PrefixCompl + FIS
            # Mask a block right before the first EOS (or at the end of the row when there is none).
            eos_indices = torch.nonzero(x == self.config.eos_token_id)
            if len(eos_indices) == 0:
                # no eos
                for row_idx, span in enumerate(span_length):
                    if span == 0:
                        continue  # skip iteration when span is 0
                    move_indices[row_idx, -span:] = torch.where(
                        torch.isin(x[row_idx, -span:], special_tokens, invert=True),
                        True,
                        move_indices[row_idx, -span:],
                    )
            else:
                for eos_row, eos_col in eos_indices:
                    if span_length[eos_row] == 0:
                        continue  # skip iteration when span is 0
                    end_idx = eos_col
                    start_idx = eos_col - span_length[eos_row]
                    move_indices[eos_row, start_idx:end_idx] = torch.where(
                        torch.isin(x[eos_row, start_idx:end_idx], special_tokens, invert=True),
                        True,
                        move_indices[eos_row, start_idx:end_idx],
                    )

            left_to_mask = (num_tokens_to_mask - move_indices.sum(-1)).clamp(min=0)
            span_length = torch.minimum(
                left_to_mask,
                torch.full_like(num_tokens_to_mask, self.config.max_span_length),  # "expanded" constant
            )

            # FIP
            # Mask a block right after BOS (or at the start of the row when there is none).
            bos_indices = torch.nonzero(x == self.config.bos_token_id)
            if len(bos_indices) == 0:
                # no bos
                for row_idx, span in enumerate(span_length):
                    if span == 0:
                        continue  # skip iteration when span is 0
                    move_indices[row_idx, :span] = torch.where(
                        torch.isin(x[row_idx, :span], special_tokens, invert=True),
                        True,
                        move_indices[row_idx, :span],
                    )
            else:
                for bos_row, bos_col in bos_indices:
                    if span_length[bos_row] == 0:
                        continue  # skip iteration when span is 0
                    start_idx = bos_col + 1
                    end_idx = start_idx + span_length[bos_row]
                    move_indices[bos_row, start_idx:end_idx] = torch.where(
                        torch.isin(x[bos_row, start_idx:end_idx], special_tokens, invert=True),
                        True,
                        move_indices[bos_row, start_idx:end_idx],
                    )
            # FIM
            # Distribute the rest as several spans separated by at least `buffer_min` clean tokens.
            left_to_mask = (num_tokens_to_mask - move_indices.sum(-1)).clamp(min=0)
            span_length = torch.minimum(
                left_to_mask,
                torch.full_like(num_tokens_to_mask, self.config.max_span_length),  # "expanded" constant
            )
            if span_length.min() <= 0:
                spans_left = torch.floor_divide(
                    left_to_mask, span_length.float().masked_fill(span_length <= 0, torch.inf)
                ).to(dtype=span_length.dtype)
            else:
                spans_left = torch.floor_divide(left_to_mask, span_length)
            clean_tokens = (num_tokens - num_tokens_to_mask).clamp(min=0)
            buffer_min = torch.floor_divide(clean_tokens, spans_left + 1)
            for row_idx, span in enumerate(span_length):  # filling with spans of mask
                if spans_left[row_idx] == 0:
                    continue  # skip iteration when no spans to fill
                filler = ([False] * buffer_min[row_idx] + [True] * span) * spans_left[row_idx]
                total_fill_len = (move_indices[row_idx].logical_not()).sum()
                move_indices_filler = torch.tensor(
                    filler + [False] * (total_fill_len - len(filler)),  # also fills "buffer_min" to the right
                    dtype=move_indices.dtype,
                    device=move_indices.device,
                )
                move_indices[row_idx, move_indices[row_idx].logical_not()] = torch.where(
                    torch.isin(x[row_idx, move_indices[row_idx].logical_not()], special_tokens, invert=True),
                    move_indices_filler,
                    False,
                )

            # ordinary noise
            # Whatever is still unmasked goes to uniformly random clean positions.
            left_to_mask = (num_tokens_to_mask - move_indices.sum(-1)).clamp(min=0)
            for row_idx, tokens_to_mask in enumerate(left_to_mask):
                if tokens_to_mask == 0:
                    continue  # skip iteration when no tokens_to_mask
                # 1. Create a 1D tensor of random permutations of indices
                indices = torch.randperm(
                    len(
                        move_indices[
                            row_idx,
                            move_indices[row_idx].logical_not()
                            & torch.isin(x[row_idx, :], special_tokens, invert=True),
                        ]
                    )
                )

                # 2. Select the first 'tokens_to_mask' indices
                selected_indices = indices[:tokens_to_mask].sort()[0]
                selected_indices_bigsize = torch.arange(len(move_indices[row_idx]), device=move_indices.device)[
                    move_indices[row_idx].logical_not() & torch.isin(x[row_idx, :], special_tokens, invert=True)
                ][selected_indices]
                move_indices[row_idx, selected_indices_bigsize] = torch.full_like(
                    move_indices[row_idx, : len(selected_indices)], True
                )
        else:
            # Independent per-position masking
            move_indices = torch.rand(*x.shape, device=x.device) < p_mask
        xt = torch.where(move_indices, self.config.mask_token_id, x)
        return xt

    @staticmethod
    def scale_to_bounds(x: torch.Tensor, new_min: torch.Tensor | float, new_max: float) -> torch.Tensor:
        """Rescale `x` so that its minimum becomes `new_min` and its maximum becomes `new_max`.

        Args:
            x: input tensor of any shape.
            new_min: lower bound of the output range.
            new_max: upper bound of the output range.

        Returns:
            Tensor of the same shape: `x` linearly mapped from `[x.min(), x.max()]` to `[new_min, new_max]`.
            If all values of `x` are equal, a tensor filled with `(new_min + new_max) / 2` is returned.
        """
        # Calculate min and max of the input tensor
        min_val = x.min()
        max_val = x.max()

        # Check if the input range is zero to avoid division by zero
        if max_val - min_val == 0:
            # If all values are the same, they remain the same within the new range if possible
            # Or you can choose to handle this case differently, e.g., return a tensor of new_min
            return torch.full_like(x, (new_min + new_max) / 2.0)

        # Normalize to [0, 1]: (x - min) / (max - min)
        normalized_x = (x - min_val) / (max_val - min_val)

        # Scale to [new_min, new_max]: normalized_x * (new_max - new_min) + new_min
        scaled_x = normalized_x * (new_max - new_min) + new_min

        return scaled_x

    def _sample_t(self, n: int):
        """Sample `n` diffusion times for training.

        Args:
            n: number of times to sample (usually the batch size).

        Returns:
            `(n,)` float tensor on `self.device`:
            - `sample_t_override > 0`: the constant `sample_t_override`;
            - otherwise `t = (1 - sampling_eps) * u + sampling_eps` with `u ~ U(0, 1)` (the global RNG is used);
              with `ordered_sampling=True`, `u` becomes `(u / n + i / n) % 1` for `i in range(n)`;
            - if `0 < sample_t_upper < 1` and `max(t) > sample_t_upper`, all values are rescaled with
              `scale_to_bounds(t, min(t), sample_t_upper)`.
        """
        if self.config.sample_t_override > 0:
            t = torch.full((n,), fill_value=self.config.sample_t_override, device=self.device)
        else:
            _eps_t = torch.rand(n, device=self.device)
            if self.config.ordered_sampling:
                offset = torch.arange(n, device=self.device) / n
                _eps_t = (_eps_t / n + offset) % 1
            t = (1 - self.sampling_eps) * _eps_t + self.sampling_eps
            if (0 < self.config.sample_t_upper < 1) and t.max() > self.config.sample_t_upper:
                lower_bound = t.min()  # Lower bound (inclusive)
                upper_bound = self.config.sample_t_upper  # Upper bound (exclusive)

                t = self.scale_to_bounds(t, lower_bound, upper_bound)
        return t

    def _process_logits(self, logits: torch.Tensor):
        """Replace NaN values in `logits` with zeros, logging a warning with the raw values when NaNs exist.

        Args:
            logits: any float tensor (typically `(batch_size, seq_len, vocab_size)`).

        Returns:
            `logits` unchanged when it is NaN-free, otherwise `torch.nan_to_num(logits)`. Infinities are left
            as they are.
        """
        if logits.isnan().any():
            logger.warning(f"logits have nans: {logits.detach().data}")
            logits = torch.nan_to_num(logits)
        return logits

    @can_return_tuple
    @merge_with_config_defaults
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        timesteps: Optional[torch.FloatTensor] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Union[tuple, CausalLMOutputWithPast, TextDiffusionLMOutputWithPast]:
        """Run the backbone in one of four modes and (when training targets are given) compute the losses.

        Args:
            input_ids: `(batch_size, seq_len)` token ids (exactly one of `input_ids` / `inputs_embeds`).
            attention_mask: `(batch_size, seq_len)` mask; `None` means "all ones" where a mask is needed.
            position_ids: `(batch_size, seq_len)` positions passed to the backbone.
            past_key_values: optional cache; when `use_cache` is on and it is `None`, a
                `DiffusionDynamicCache` is created.
            inputs_embeds: embeddings alternative to `input_ids`.
            labels: `(batch_size, seq_len)` targets already shifted relative to `logits`; `-100` marks ignored
                positions. `None` switches to inference mode.
            use_cache: defaults to `config.use_cache` in eval and to `False` in training.
            cache_position: passed to the backbone in the slotted-mode branches.
            timesteps: training only; an `int` is stored into `self.T` (and reset to `None`), otherwise a
                `(batch_size,)` tensor of diffusion times.
            **kwargs: forwarded to the backbone; `masked_indices`, `p_mask` and `answer_lengths` are popped
                from it and used by the slotted-training branch only.

        Returns:
            `TextDiffusionLMOutputWithPast` with `loss` (`None` in inference), `logits`, `past_key_values`,
            `hidden_states`, `attentions`, `loss_seq`, `loss_dif`, `acc_seq`, `acc_dif`.
            The branch is selected as follows:
            1. `labels is None` and `generation_config.slotted_generation` - plain backbone forward pass, raw
               logits (used by `generate_slotted`).
            2. `labels is None` and not `generation_config.slotted_generation` - MDM inference: tokens are re-sorted
               so that clean tokens come first, the `min(unmasked) + max(masked)` prefix is passed to the backbone under
               `torch.no_grad()`, and the logits are scattered back to the original order.
            3. `labels is not None` and `config.slotted_training` - slotted training: AR cross-entropy on
               non-masked positions plus MDM cross-entropy (divided by `p_mask`) on masked positions, mixed
               with weights `(1 - diffusion_loss_proportion, diffusion_loss_proportion)`. Requires
               `masked_indices`, `p_mask` and `answer_lengths` broadcastable with `labels`.
            4. `labels is not None` and not `slotted_training` - non-slotted training: a diffusion time is sampled
               (or taken from `timesteps`), the input is noised with `q_xt`, and both a clean-input (AR) pass and
               a noisy-input (diffusion) pass are run; only positions masked by `q_xt` contribute to the loss.
               The returned logits are the sum of the log-softmax-normalized logits of both passes.
            Raises `ValueError` if not exactly one of `input_ids` / `inputs_embeds` is given.
        """
        masked_indices: Optional[torch.Tensor] = kwargs.pop("masked_indices", None)
        p_mask: Optional[torch.Tensor] = kwargs.pop("p_mask", None)
        answer_lengths: Optional[torch.Tensor] = kwargs.pop("answer_lengths", None)

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        use_cache = (
            use_cache
            if use_cache is not None
            else (getattr(self.config, "use_cache", False) if not self.training else False)
        )

        if use_cache and past_key_values is None:
            past_key_values = DiffusionDynamicCache(config=self.config)

        batch_size = input_ids.shape[0]
        loss = None
        sequential_loss_per_token = None
        diffusion_loss_per_token = None
        acc_seq = None
        acc_dif = None
        do_sequential = self.config.diffusion_loss_proportion != 1
        do_diffusion = self.config.diffusion_loss_proportion != 0
        ### Slotted inference
        if labels is None and self.generation_config.slotted_generation:
            ### Slotted generation
            model_output: BaseModelOutputWithPast = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                **kwargs,
            )
            logits_predicted = model_output[0]
        elif labels is None and not self.generation_config.slotted_generation:
            ### Forward pass if not slotted inference
            # MDM inference: clean tokens are sorted to the front, all masked tokens to the back; only the
            # prefix `min(unmasked) + max(masked)` is fed to the backbone and the logits are restored to the
            # original order.
            if attention_mask is None:
                attention_mask = torch.ones_like(input_ids)
            local_num_tokens = input_ids.shape[1]
            masked = input_ids == self.config.mask_token_id
            masked = torch.logical_and(masked, attention_mask)
            masked_tokens_count = masked.sum(dim=1)
            unmasked_tokens = local_num_tokens - masked_tokens_count  # known tokens, clean tokens

            shuffling = self.config.diffusion_shuffle
            keep_mask_unshuffled = False

            sort_idx = _sort_indices_only(
                input_ids,
                shuffle=shuffling,
                mask_token_id=self.config.mask_token_id,
                masked=masked,
                keep_masks_unshuffled=keep_mask_unshuffled,
            )
            x = torch.gather(input_ids, dim=1, index=sort_idx)
            if sort_idx is not None:  # attention mask should be sorted accordingly
                attention_mask = torch.gather(attention_mask, dim=1, index=sort_idx)
                position_ids = (
                    torch.arange(start=0, end=x.shape[1]).to(device=x.device).to(dtype=torch.long).unsqueeze(0)
                )
                if (batch_size := input_ids.shape[0]) != position_ids.shape[0]:
                    position_ids = position_ids.expand(batch_size, -1)
                position_ids = torch.gather(position_ids, dim=1, index=sort_idx)

            curr_k_start = unmasked_tokens.min()
            k = masked_tokens_count.max()

            curr_k_end = curr_k_start + k

            current_input = x[:, :curr_k_end]
            current_attention_mask = attention_mask[:, :curr_k_end]
            current_position_ids = position_ids[:, :curr_k_end]
            with torch.no_grad():
                model_output: BaseModelOutputWithPast = self.backbone(
                    input_ids=current_input,
                    attention_mask=current_attention_mask,
                    position_ids=current_position_ids,
                    past_key_values=past_key_values,
                    use_cache=use_cache,
                    labels=None,
                    cache_position=None,
                    **kwargs,
                )
            logits = model_output[0]

            if sort_idx is not None:
                sort_idx_reversed = get_reverse_indices(sort_idx)
                logits = torch.gather(
                    logits.detach(),
                    dim=1,
                    index=sort_idx_reversed.unsqueeze(-1).expand(-1, -1, logits.shape[-1]),
                ).contiguous()
            logits_predicted = logits

        ### Slotted training
        # Targets: `labels`, position mask `masked_indices`, masking probability `p_mask` and
        # `answer_lengths` (normalizer of the MDM loss).
        if labels is not None and self.config.slotted_training:
            model_output: BaseModelOutputWithPast = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                **kwargs,
            )
            if self.config.extra_processing:
                logits = self._process_logits(model_output[0])
            else:
                logits = model_output[0]
            if not torch.isfinite(logits).all():
                logger.warning(f"logits has nans or infs: {logits.detach().data}")

            com_logits = logits.float()
            # Flatten the tokens
            com_logits = com_logits.view(-1, self.config.vocab_size)
            labels = labels.view(-1)  # labels already shift
            masked_indices = masked_indices.view(-1)
            p_mask = p_mask.view(-1)
            answer_lengths = answer_lengths.view(-1)
            labels = labels.to(com_logits.device)

            if do_sequential:
                # AR loss
                AR_indices = masked_indices.logical_not()
                # Guard both cases: no unmasked (AR) positions at all, and all AR targets ignored
                if labels[AR_indices].numel() == 0 or labels[AR_indices].max() == -100:
                    # if every target is ignored, then consider loss to be 0
                    AR_loss = torch.tensor(0.0).to(com_logits.device)
                else:
                    AR_loss = cross_entropy(
                        com_logits[AR_indices],
                        labels[AR_indices],
                        ignore_index=-100,
                        reduction="mean",
                    )
                    # calc acc_seq
                    target = labels[AR_indices]
                    prediction = com_logits[AR_indices].detach().argmax(-1)
                    acc_seq = torch.where(target != -100, target.eq(prediction), False).sum() / (target != -100).sum()

                sequential_loss_per_token = AR_loss

            else:
                sequential_loss_per_token = torch.tensor([0.0]).to(input_ids.device)

            if do_diffusion:
                # #########
                # MDM loss
                MDM_token_loss = (
                    cross_entropy(
                        com_logits[masked_indices],
                        labels[masked_indices],
                        ignore_index=-100,
                        reduction="none",
                    )
                    / p_mask[masked_indices]
                )
                # calc acc_dif
                target = labels[masked_indices]
                prediction = com_logits[masked_indices].detach().argmax(-1)
                acc_dif = torch.where(target != -100, target.eq(prediction), False).sum() / (target != -100).sum()
                MDM_loss = torch.sum(MDM_token_loss / answer_lengths[masked_indices]) / batch_size
                diffusion_loss_per_token = MDM_loss

            else:
                diffusion_loss_per_token = torch.tensor([0.0]).to(input_ids.device)

            loss = (
                self.config.diffusion_loss_proportion * diffusion_loss_per_token
                + (1 - self.config.diffusion_loss_proportion) * sequential_loss_per_token
            )
            logits_predicted = logits
        elif labels is not None and not self.config.slotted_training:
            # Diffusion training: sample t, noise x with `q_xt`, run the clean (AR) and noisy (diffusion) passes.
            if isinstance(timesteps, int):
                self.T = timesteps
                timesteps = None

            ##### create noisy input (one for all steps)
            if timesteps is None:
                timesteps = self._sample_t(batch_size)
            assert timesteps.shape[0] == batch_size
            if self.T > 0:
                timesteps = (timesteps * self.T).to(torch.int)
                timesteps = timesteps / self.T
                # timesteps \in {1/T, 2/T, ..., 1}
                timesteps += 1 / self.T

            if self.config.simple_masking:
                p_mask = timesteps.unsqueeze(-1)
            else:
                dalpha_t, alpha_t = self.noise(timesteps)
                alpha_t = alpha_t.unsqueeze(-1)
                p_mask = 1 - alpha_t
            assert p_mask.ndim == 2

            noisy_input = self.q_xt(input_ids, p_mask=p_mask)  # noisy sample
            # Sort clean tokens first and masked tokens after them (masks in random order).
            if self.config.noise_sorting:
                # sort inputs and targets before passing to the model
                sort_idx = _sort_indices_only(
                    noisy_input, shuffle=self.config.diffusion_shuffle, mask_token_id=self.config.mask_token_id
                )
                noisy_input_sorted = torch.gather(noisy_input, dim=1, index=sort_idx)
                input_sorted = torch.gather(input_ids, dim=1, index=sort_idx)
                attention_mask_sorted = None
                if attention_mask is not None:
                    attention_mask_sorted = torch.gather(attention_mask, dim=1, index=sort_idx)
                sort_idx_reversed = get_reverse_indices(sort_idx)
                if cache_position is None:
                    past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
                    cache_position: torch.Tensor = torch.arange(
                        past_seen_tokens, past_seen_tokens + input_ids.shape[1], device=input_ids.device
                    )

                if position_ids is None:
                    position_ids = cache_position.unsqueeze(0)
                    if batch_size != position_ids.shape[0]:
                        position_ids = position_ids.expand(batch_size, -1)
                position_ids = torch.gather(position_ids, dim=1, index=sort_idx)
                x0 = input_sorted
                x_noisy = noisy_input_sorted
            else:
                x0 = input_ids
                x_noisy = noisy_input
                sort_idx = None
                sort_idx_reversed = None

            ##### end create noisy input
            logits_output = []

            if do_sequential:
                #### sequential AR-like, no sorting, no masking
                # Clean input; loss only on positions that are masked in the noisy copy.
                attention_mask_sequential = attention_mask_sorted if self.config.noise_sorting else attention_mask
                model_output = self.backbone.forward(
                    x0,  # clean input
                    attention_mask=attention_mask_sequential,
                    position_ids=position_ids,
                )
                if self.config.extra_processing:
                    logits = self._process_logits(model_output[0])
                else:
                    logits = model_output[0]
                if not torch.isfinite(logits).all():
                    logger.warning(f"logits has nans or infs: {logits.detach().data}")
                dont_learn = (
                    x_noisy != self.config.mask_token_id
                )  # clean, not masked tokens - we don't want to learn on them
                if attention_mask is not None:
                    dont_learn = torch.logical_or(dont_learn, torch.logical_not(attention_mask_sequential))
                target = torch.where(dont_learn, -100, x0)

                loss = self.loss_function(
                    logits=logits,
                    labels=target,
                    vocab_size=self.vocab_size,
                    num_items_in_batch=kwargs.get("num_items_in_batch"),
                    add_loss_path=self.config.add_loss_path,
                )
                # calc acc_seq
                prediction = logits.detach().argmax(-1)
                acc_seq = torch.where(target != -100, target.eq(prediction), False).sum() / (target != -100).sum()
                # output sorted back and detached logits to properly work with metrics
                if self.config.noise_sorting:
                    logits_sorted_back = torch.gather(
                        logits.detach(),
                        dim=1,
                        index=sort_idx_reversed.unsqueeze(-1).expand(-1, -1, logits.shape[-1]),
                    ).contiguous()
                else:
                    logits_sorted_back = logits.detach()
                # scale detached logits output
                logits_output.append(
                    logits_sorted_back
                    - torch.logsumexp(logits_sorted_back, dim=-1)
                    .to(logits_sorted_back.dtype)
                    .unsqueeze(-1)
                    .expand(-1, -1, logits_sorted_back.shape[-1])
                )
                if self.config.unnormalized_loss:
                    num_recons = logits.shape[0]
                elif attention_mask is not None:
                    num_recons = attention_mask_sequential.sum()
                else:
                    num_recons = logits.shape[1]
                sequential_loss = loss.sum()
                sequential_loss_per_token = sequential_loss / num_recons

                #### END sequential AR-like, no sorting, no masking

            else:
                sequential_loss_per_token = torch.tensor([0.0]).to(input_ids.device)

            if do_diffusion:
                # Noisy input; per-token loss is reweighted by `loss_scale`, and only masked positions are learned.
                if self.config.noise_sorting:
                    valid_tokens_diffusion = attention_mask_sorted
                else:
                    valid_tokens_diffusion = attention_mask
                    sort_idx = None
                    sort_idx_reversed = None

                model_output: BaseModelOutputWithPast = self.backbone.forward(
                    x_noisy,
                    attention_mask=valid_tokens_diffusion,
                    position_ids=position_ids,
                )

                if self.config.extra_processing:
                    logits = self._process_logits(model_output[0])
                else:
                    logits = model_output[0]
                if not torch.isfinite(logits).all():
                    logger.warning(f"logits has nans or infs: {logits.detach().data}")
                # -100 we don't want to learn, x0 we want to learn
                dont_learn = (
                    x_noisy != self.config.mask_token_id
                )  # clean, not masked tokens - we don't want to learn on them
                if attention_mask is not None:
                    dont_learn = torch.logical_or(dont_learn, torch.logical_not(valid_tokens_diffusion))
                target = torch.where(dont_learn, -100, x0)
                if self.config.simple_masking:
                    loss_scale = 1 / p_mask
                else:
                    loss_scale = -dalpha_t / p_mask  # p_mask == 1 - alpha_t
                loss = self.loss_function(
                    logits=logits,
                    labels=target,
                    loss_scale=loss_scale,
                    vocab_size=self.vocab_size,
                    num_items_in_batch=kwargs.get("num_items_in_batch"),
                    add_loss_path=self.config.add_loss_path,
                )
                # calc acc_dif
                prediction = logits.detach().argmax(-1)
                acc_dif = torch.where(target != -100, target.eq(prediction), False).sum() / (target != -100).sum()
                # output sorted back and detached logits to properly work with metrics
                if self.config.noise_sorting:
                    logits_sorted_back = torch.gather(
                        logits.detach(),
                        dim=1,
                        index=sort_idx_reversed.unsqueeze(-1).expand(-1, -1, logits.shape[-1]),
                    ).contiguous()
                else:
                    logits_sorted_back = logits.detach()
                # scale detached logits output
                logits_output.append(
                    logits_sorted_back
                    - torch.logsumexp(logits_sorted_back, dim=-1)
                    .to(logits_sorted_back.dtype)
                    .unsqueeze(-1)
                    .expand(-1, -1, logits_sorted_back.shape[-1])
                )

                if self.config.scale_by_batch:
                    num_diffusion = valid_tokens_diffusion.sum()
                elif self.config.unnormalized_loss:
                    num_diffusion = logits.shape[0]
                else:
                    num_diffusion = torch.logical_not(dont_learn).sum()
                diffusion_loss = loss.sum()
                diffusion_loss_per_token = diffusion_loss / num_diffusion
            else:
                diffusion_loss_per_token = torch.tensor([0.0]).to(input_ids.device)

            loss = (
                self.config.diffusion_loss_proportion * diffusion_loss_per_token
                + (1 - self.config.diffusion_loss_proportion) * sequential_loss_per_token
            )
            logits_predicted = (
                logits_output[0].add(logits_output[1]).contiguous() if len(logits_output) > 1 else logits_output[0]
            )

        return TextDiffusionLMOutputWithPast(
            loss=loss,
            logits=logits_predicted,
            past_key_values=model_output.past_key_values,
            hidden_states=model_output.hidden_states,
            attentions=model_output.attentions,
            loss_seq=sequential_loss_per_token,
            loss_dif=diffusion_loss_per_token,
            acc_seq=acc_seq,
            acc_dif=acc_dif,
        )

    def loss_function(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        vocab_size: int,
        loss_scale: Optional[Union[torch.Tensor, int, float]] = None,
        num_items_in_batch: Optional[torch.Tensor] = None,
        ignore_index: int = -100,
        add_loss_path: bool = False,
    ) -> torch.Tensor:
        """Per-token cross-entropy with optional loss reweighting.

        Args:
            logits: `(batch_size, seq_len, vocab_size)` logits (upcast to float internally).
            labels: `(batch_size, seq_len)` targets; positions equal to `ignore_index` get zero loss.
            vocab_size: vocabulary size used to flatten `logits`.
            loss_scale: `None`, a number or a tensor broadcastable to `(batch_size, seq_len)`; when given, each
                token loss is multiplied by it.
            num_items_in_batch: accepted for Trainer compatibility; not used.
            ignore_index: target value that is ignored in the cross-entropy.
            add_loss_path: when `True`, each loss is multiplied by `1 + exp(-loss)` (detached factor).

        Returns:
            `(batch_size, seq_len)` tensor of per-token losses (already multiplied by `loss_scale` and the
            `add_loss_path` factor when requested).
        """
        batch_size = logits.shape[0]

        # Flatten the tokens
        logits = logits.view(-1, vocab_size)

        # Flatten the tokens
        labels = labels.view(-1)
        # Enable model parallelism
        labels = labels.to(logits.device)

        # Upcast to float if we need to compute the loss to avoid potential precision issues
        logits = logits.float()

        loss = cross_entropy(
            logits, labels, ignore_index=ignore_index, reduction="none"
        )  # "subs_parameterization" happens inside, sort of
        if add_loss_path:
            loss = loss * (1 + (-loss).detach().exp())
        if loss_scale is not None:
            loss = loss_scale * loss.view(batch_size, -1)
        else:
            loss = loss.view(batch_size, -1)

        return loss

    def _prepare_position_ids_for_generation(self, inputs_tensor, model_kwargs):
        """
        Tries to infer position ids given attention mask and past kv cache length. All instances when
        `position_ids=None` should call this method.

        Args:
            inputs_tensor: token ids (or embeddings) of the current input.
            model_kwargs: generation kwargs; `attention_mask` and `past_key_values` are used if present.

        Returns:
            `(batch_size, seq_len)` long position ids: `cumsum(attention_mask) - 1` with padded positions set to
            0 when a mask is given, otherwise `arange(seq_length + past_length)` (padded to the batch size).
        """
        # `input_ids` may be present in the model kwargs, instead of being the main input (e.g. multimodal model)
        if "input_ids" in model_kwargs and model_kwargs["input_ids"].shape[1] > 0:
            inputs_tensor = model_kwargs["input_ids"]

        seq_length = inputs_tensor.shape[1]

        if (attention_mask := model_kwargs.get("attention_mask")) is not None:
            position_ids = attention_mask.long().cumsum(-1) - 1
            # We need this as otherwise padding tokens appear as -1 in position
            position_ids = position_ids.masked_fill(attention_mask == 0, 0)
        else:
            past_length = 0
            if (cache := model_kwargs.get("past_key_values")) is not None:
                past_length = cache.get_seq_length()

            position_ids = torch.arange(seq_length + past_length, dtype=torch.long, device=inputs_tensor.device)
            position_ids = position_ids.unsqueeze(0)
        return position_ids

    def _get_deprecated_gen_repo(
        self,
        generation_mode: GenerationMode,
        trust_remote_code: bool,
        custom_generate: str | None = None,
    ) -> str | None:
        """
        Returns the Hub repo for a deprecated generation mode, if any.

        Args:
            generation_mode: generation mode requested by the generation config.
            trust_remote_code: whether the caller allowed loading remote code.
            custom_generate: custom generation recipe, if any.

        Returns:
            The repo name from `GENERATION_MODES_MAPPING` when the mode was moved to a `custom_generate` repo
            (and no `custom_generate` was given), `None` for modes that stay local. Emits a warning in the
            moved case and raises `ValueError` if `trust_remote_code` is not `True`.
        """
        if custom_generate is not None or "/" not in (repo := GENERATION_MODES_MAPPING[generation_mode]):
            return None

        logger.warning_once(
            f"{generation_mode.name.replace('_', ' ').title()} was moved to a `custom_generate` repo: https://hf.co/{repo}. "
            f"To prevent loss of backward compatibility, add `custom_generate='{repo}'` "
            "to your `generate` call before v4.62.0."
        )
        if not trust_remote_code:
            raise ValueError(
                f"{generation_mode.name.replace('_', ' ').title()} requires `trust_remote_code=True` in your `generate` call, "
                f"since it loads https://hf.co/{repo}."
            )
        return repo

    def _extract_generation_mode_kwargs(
        self,
        custom_generate,
        kwargs,
        synced_gpus,
        assistant_model,
        streamer,
    ) -> dict[str, Any]:
        """
        Extracts and returns the generation mode related keyword arguments from the provided kwargs.

        Args:
            custom_generate: custom generation callable or recipe name.
            kwargs: generation kwargs; `tokenizer` and `assistant_tokenizer` are popped from it, and for a
                custom callable its extra parameters are popped too.
            synced_gpus: explicit value; when `None` it is derived from DeepSpeed ZeRO-3 / FSDP and world size.
            assistant_model, streamer: forwarded as is.

        Returns:
            Dict with the non-`None` of `tokenizer`, `assistant_tokenizer`, `assistant_model`, `streamer`,
            `synced_gpus` (plus extra kwargs of a custom `custom_generate` callable).
        """
        generation_mode_kwargs = {
            "tokenizer": kwargs.pop("tokenizer", None),
            "assistant_tokenizer": kwargs.pop("assistant_tokenizer", None),
            "assistant_model": assistant_model,
            "streamer": streamer,
        }
        world_size = _get_torch_distributed_world_size()
        generation_mode_kwargs["synced_gpus"] = (
            (is_deepspeed_zero3_enabled() or is_fsdp_managed_module(self)) and world_size > 1
            if synced_gpus is None
            else synced_gpus
        )
        generation_mode_kwargs = {k: v for k, v in generation_mode_kwargs.items() if v is not None}
        # Custom_generate callables can have their own set of arguments
        # To extract them, we compare the signature with the standard _sample method
        if isinstance(custom_generate, Callable):
            usual_mode_kwargs = inspect.signature(GenerationMixin._sample).parameters.keys()
            custom_generate_kwargs = inspect.signature(custom_generate).parameters.keys()
            new_custom_keys = custom_generate_kwargs - usual_mode_kwargs
            generation_mode_kwargs = {k: kwargs.pop(k) for k in new_custom_keys if k in kwargs}
        return generation_mode_kwargs

    def _prepare_special_tokens(
        self,
        generation_config: ZaryaGenerationConfig,
        kwargs_has_attention_mask: bool | None = None,
        device: torch.device | str | None = None,
        batch_size: int | None = None,
    ):
        """
        Prepares the special tokens for generation, overwriting the generation config with their processed versions
        converted to tensor.

        Note that `generation_config` is changed in place and stops being serializable after this method is called.
        That is no problem if called within `generate` (`generation_config` is a local copy that doesn't leave the
        function). However, if called outside `generate`, consider creating a copy of `generation_config` first.

        Args:
            generation_config: config modified in place: new attributes `_bos_token_tensor`, `_eos_token_tensor`,
                `_pad_token_tensor`, `_decoder_start_token_tensor` are written (tensors or `None`).
            kwargs_has_attention_mask: whether the caller supplied an attention mask; controls padding warnings.
            device: device of the created tensors (defaults to `self.device`).
            batch_size: if `None` or `> 1` the input is treated as batched, which enables some warnings.

        Returns:
            None.
        """

        # Convert special tokens to tensors
        def _tensor_or_none(token, device=None):
            if token is None:
                return token

            device = device if device is not None else self.device
            if isinstance(token, torch.Tensor):
                return token.to(device)
            return torch.tensor(token, device=device, dtype=torch.long)

        bos_token_tensor = _tensor_or_none(generation_config.bos_token_id, device=device)
        eos_token_tensor = _tensor_or_none(generation_config.eos_token_id, device=device)
        pad_token_tensor = _tensor_or_none(generation_config.pad_token_id, device=device)
        decoder_start_token_tensor = _tensor_or_none(generation_config.decoder_start_token_id, device=device)
        is_batched_sequence = batch_size is None or batch_size > 1

        # for BC we also try to get `decoder_start_token_id` or `bos_token_id` (#30892)
        if self.config.is_encoder_decoder:
            decoder_start_token_tensor = (
                decoder_start_token_tensor if decoder_start_token_tensor is not None else bos_token_tensor
            )

        # We can have more than one eos token. Always treat it as a 1D tensor (when it exists).
        if eos_token_tensor is not None and eos_token_tensor.ndim == 0:
            eos_token_tensor = eos_token_tensor.unsqueeze(0)

        # Set pad token if unset (and there are conditions to do so)
        if pad_token_tensor is None and eos_token_tensor is not None:
            # Only emits the warnings if batch_size>1, as batch_size==1 means no padding, thus no problems
            if kwargs_has_attention_mask is not None and not kwargs_has_attention_mask and is_batched_sequence:
                logger.warning(
                    "The attention mask and the pad token id were not set, with a batched input. As a consequence, you may "
                    "observe unexpected behavior. Please pass your input's `attention_mask` to obtain reliable results."
                )
            pad_token_tensor = eos_token_tensor[0]

        # Sanity checks/warnings
        if self.config.is_encoder_decoder and decoder_start_token_tensor is None:
            raise ValueError(
                "`decoder_start_token_id` or `bos_token_id` has to be defined for encoder-decoder generation."
            )
        if eos_token_tensor is not None and torch.isin(eos_token_tensor, pad_token_tensor).any():
            # Only emits the warning if batch_size>1, as batch_size==1 means no padding, thus no problems
            if kwargs_has_attention_mask is not None and not kwargs_has_attention_mask and is_batched_sequence:
                logger.warning_once(
                    "The attention mask is not set with a batched input, and cannot be inferred from input because pad token "
                    "is same as eos token. As a consequence, you may observe unexpected behavior. Please pass your input's "
                    "`attention_mask` to obtain reliable results."
                )
        if eos_token_tensor is not None and (torch.is_floating_point(eos_token_tensor) or (eos_token_tensor < 0).any()):
            logger.warning(
                f"`eos_token_id` should consist of positive integers, but is {eos_token_tensor}. Your generation "
                "will not stop until the maximum length is reached. Depending on other flags, it may even crash."
            )

        # Update generation config with the updated special tokens tensors
        # NOTE: this must be written into a different attribute name than the one holding the original special tokens
        # (in their non-tensor form), in order to enable end-to-end compilation. See
        # https://pytorch.org/docs/stable/torch.compiler_cudagraph_trees.html#limitations
        generation_config._bos_token_tensor = bos_token_tensor
        generation_config._eos_token_tensor = eos_token_tensor
        generation_config._pad_token_tensor = pad_token_tensor
        generation_config._decoder_start_token_tensor = decoder_start_token_tensor

    @torch.no_grad()
    def generate_samples(
        self,
        input_ids,
        attention_mask=None,
        past_key_values=None,
        sequential_phase_only=False,
        diffusion_phase_only=False,
        **model_kwargs,
    ):
        """
        Generate samples from the model.

        Masked-token (MDM) decoding: masked positions are unmasked in groups of `k` tokens per step, in the
        order produced by `_sort_indices_only` (random order for the diffusion steps, left to right for the
        remaining sequential steps). Every step runs one backbone forward pass and fills `k` positions with a
        Gumbel-max trick over the logits of the same step (mask token excluded when `temperature < 1` or
        `top_p < 1`).

        Args:
            input_ids: `(batch_size, seq_len)` prompt already padded with `mask_token_id` up to the final
                length to be produced.
            attention_mask: `(batch_size, seq_len)` mask; when given, masks outside it are ignored.
            past_key_values: optional input cache; replaced by a fresh `DiffusionDynamicCache` when the kv cache
                is enabled, otherwise the computation runs without cache.
            sequential_phase_only: unmask one token at a time, left to right.
            diffusion_phase_only: put all remaining tokens into the last diffusion step.
            **model_kwargs: unused remaining kwargs.

        Returns:
            `(batch_size, seq_len)` long tensor with all masked positions filled, in the original token order.
            Uses the global RNG (`torch.rand`) unless `temperature == 0`; reproducibility requires a fixed seed.
            Raises `AssertionError` if both phase flags are set.
        """
        assert not (sequential_phase_only and diffusion_phase_only), (
            "diffusion_phase_only and sequential_phase_only can't be both True"
        )
        num_steps = self.generation_config.T
        ignore_noise_schedule = self.generation_config.ignore_noise_schedule
        batch_size = input_ids.shape[0]

        local_num_tokens = input_ids.shape[1]
        masked = input_ids == self.config.mask_token_id
        if attention_mask is not None:
            masked = torch.logical_and(masked, attention_mask)
        masked_tokens_count = masked.sum(dim=1)
        if num_steps <= 0:
            num_steps = torch.ceil(masked_tokens_count.max() / self.auto_unmask).int().item()
        if ignore_noise_schedule and masked_tokens_count.max() < num_steps:
            num_steps = masked_tokens_count.max().item()
        unmasked_tokens = local_num_tokens - masked_tokens_count  # known tokens, clean tokens

        unmask_k_tokens, unmask_timesteps = self._tokens_unmasked_per_step(
            num_steps,
            masked_tokens_count.max(),
            diffusion_phase_only=diffusion_phase_only,
            ignore_noise_schedule=ignore_noise_schedule,
        )
        num_diffusion_tokens = sum(unmask_k_tokens)
        num_sequential_tokens = masked_tokens_count.max() - num_diffusion_tokens

        if sequential_phase_only:
            shuffling = self.config.sequential_shuffle
            keep_mask_unshuffled = True
        else:
            shuffling = self.config.diffusion_shuffle
            keep_mask_unshuffled = False

        sort_idx = _sort_indices_only(
            input_ids,
            mask_token_id=self.config.mask_token_id,
            masked=masked,
            shuffle=shuffling,
            keep_masks_unshuffled=keep_mask_unshuffled,
        )
        # for tokens to be generated by sequential, don't shuffle (set order from left to right)
        sort_idx[:, (unmasked_tokens.min() + num_diffusion_tokens) :] = (
            sort_idx[:, (unmasked_tokens.min() + num_diffusion_tokens) :].sort().values
        )
        x = torch.gather(input_ids, dim=1, index=sort_idx)
        if sort_idx is not None:  # attention mask should be sorted accordingly
            attention_mask = torch.gather(attention_mask, dim=1, index=sort_idx)
            position_ids = torch.arange(start=0, end=x.shape[1]).to(device=x.device).to(dtype=torch.long).unsqueeze(0)
            if (batch_size := input_ids.shape[0]) != position_ids.shape[0]:
                position_ids = position_ids.expand(batch_size, -1)
            position_ids = torch.gather(position_ids, dim=1, index=sort_idx)

        if sequential_phase_only:
            unmask_k_tokens = [1] * masked_tokens_count.max()
        else:
            unmask_k_tokens = unmask_k_tokens + [1] * num_sequential_tokens

        assert sum(unmask_k_tokens) + unmasked_tokens.min() == input_ids.shape[1]

        kv_cache = self.generation_config.use_cache
        if kv_cache:
            past_key_values = past_key_values
            if past_key_values is None:
                past_key_values = DiffusionDynamicCache()
        else:
            past_key_values = None

        # One iteration per unmasking step: `k` = number of positions filled at this step.
        for i, k in enumerate(unmask_k_tokens):
            curr_k_start = unmasked_tokens.min()
            if uneven_slices := (
                batch_size > 1 and unmasked_tokens.unique().shape[0] > 1
            ):  # batch, may have different slices to fill
                real_unmasked = torch.where(
                    (k_difference := curr_k_start + k - unmasked_tokens).greater(0), k_difference, 0
                )
                indices_to_fill = [
                    (idx, torch.arange(unmasked_tokens[idx], unmasked_tokens[idx] + add_to_input))
                    for idx, add_to_input in enumerate(real_unmasked)
                    if add_to_input > 0
                ]
            else:
                indices_to_fill = slice(curr_k_start, curr_k_start + k)
            if i == 0:
                last_k_start = 0
            else:
                last_k_start = curr_k_start - unmask_k_tokens[i - 1]

            curr_k_end = curr_k_start + k
            if kv_cache:
                # expect x to be sorted
                current_input = x[:, last_k_start:curr_k_end]
                current_attention_mask = attention_mask[:, :curr_k_end]
                current_position_ids = position_ids[:, last_k_start:curr_k_end]
            else:
                current_input = x[:, :curr_k_end]
                current_attention_mask = attention_mask[:, :curr_k_end]
                current_position_ids = position_ids[:, :curr_k_end]

            output = self.backbone(
                input_ids=current_input,
                attention_mask=current_attention_mask,
                position_ids=current_position_ids,
                past_key_values=past_key_values,
                labels=None,
                use_cache=kv_cache,
                cache_position=None,
            )
            logits = output.logits
            if kv_cache:
                past_key_values = output.past_key_values
                # need to store in cache only what was unmasked before this step
                # (the newly filled positions are recomputed on the next step with their real tokens)
                if past_key_values.get_seq_length() > curr_k_start:
                    past_key_values.crop(-(past_key_values.get_seq_length() - curr_k_start))
            if self.generation_config.use_float64:
                logits = logits.to(torch.float64)
            if 0 < self.generation_config.temperature < 1:
                logits[:, :, self.config.mask_token_id] = self.neg_infinity
                logits = logits / self.generation_config.temperature
            if self.generation_config.top_p < 1:
                logits[:, :, self.config.mask_token_id] = self.neg_infinity
                # top_k_top_p_filtering takes in logits (normalized or
                # unnormalized) and returns logits (unnormalized)
                logits = top_k_top_p_filtering(logits, top_p=self.generation_config.top_p)
            # logits is unnormalized, but that's okay
            # with the gumbel max trick because normalized and
            # unnormalized logits differ by a constant, i.e.,
            # the log normalizing constant, which doesn't
            # affect the argmax operation
            # generate noise on the fly to avoid memory issues
            # `noise` is standard Gumbel noise; `argmax(logits + noise)` samples from softmax(logits).
            u = torch.rand(
                (batch_size, k, logits.shape[2]),
                device=logits.device,
                dtype=logits.dtype,
            )
            noise = -torch.log(-torch.log(u))
            if kv_cache:
                y = (logits[:, (curr_k_start - last_k_start) :, :] + noise).argmax(-1)
            else:
                # doesn't matter if part was clean already - later we pick only specifics
                y = (logits[:, slice(curr_k_start, curr_k_start + k), :] + noise).argmax(-1)

            if uneven_slices:  # batch, may have different slices to fill
                # Rows with fewer masks receive their share from the tail of `y`
                for idx, coord in indices_to_fill:
                    x[idx, coord] = y[idx, -real_unmasked[idx] :]
                unmasked_tokens += real_unmasked
            else:
                x[:, indices_to_fill] = y
                unmasked_tokens += k

        if sort_idx is not None:
            # Restore the original token order
            sort_idx_reversed = get_reverse_indices(sort_idx)
            x = torch.gather(x, dim=1, index=sort_idx_reversed)
        return x

    @staticmethod
    @torch.no_grad()
    def generate_slotted(
        self: "PreTrainedModel",
        input_ids: torch.LongTensor,
        logits_processor: LogitsProcessorList,
        stopping_criteria: StoppingCriteriaList,
        generation_config: ZaryaGenerationConfig,
        streamer: Optional = None,
        **model_kwargs,
    ) -> Union[ZaryaGenerationOutput, torch.LongTensor]:
        """
        Generate text using speculative decoding approach.

        Slotted generation for a single sequence. The tokens to generate are split into blocks and slots
        (see `_build_blocks`). Inside a block, one MDM forward pass drafts all slot tokens, one AR forward
        pass verifies the chosen slots, and the slots whose first-token probability exceeds `slot_threshold`
        (or the most probable one, if none) are processed:
        - phase A (`_accept_verified_prefix`): whole slots whose tokens pass `token_threshold` are accepted;
        - phase B (`_speculative_refinement`): the remaining tokens of the chosen slots are refined
          iteratively until all are accepted or EOS / a stopping criterion triggers.
        Generation stops at the first EOS; the returned sequences are cut at EOS.

        Args:
            self: the `Zarya` instance (static method, passed explicitly by `generate`).
            input_ids: `(batch_size, prompt_len)` prompt, which may contain mask tokens (then the masks are
                filled in place and the rest of the tokens are generated after the prompt).
            logits_processor: accepted for interface compatibility; not used.
            stopping_criteria: list without `MaxLengthCriteria` (copied and filtered here); the remaining
                criteria are used as an early stop inside phases A and B.
            generation_config: `ZaryaGenerationConfig`; read: `max_new_tokens` / `max_length`,
                `temperature`, `repetition_penalty`, `slot_size`, `serial_num_blocks`, `slot_threshold`,
                `token_threshold`, `return_dict_in_generate`, `compile_config`, `use_cache`.
            streamer: only `streamer.end()` is called at the end; generated tokens are not streamed.
            **model_kwargs: passed to `_init_generation_state` (`attention_mask`, `position_ids`); a provided
                cache is returned as is in the output object.

        Returns:
            `ZaryaGenerationOutput` when `return_dict_in_generate=True` (with `tokens_per_forward` = sum of TPF
            contributions / number of forward passes), otherwise a `(batch_size, seq_len)` long tensor with tokens
            sorted by position. `use_cache=False` only affects passes made outside the slot algorithm.
        """
        # init values
        # pad_token_id = generation_config._pad_token_tensor
        return_dict_in_generate = generation_config.return_dict_in_generate

        batch_size = input_ids.shape[0]

        # # `pad_token_id` is created on `inputs_tensor.device` in `_prepare_special_tokens`.
        # # `inputs_tensor` and `input_ids` can live on different devices, so we need to
        # # realign `pad_token_id` with `input_ids` to avoid cross-device ops below.
        # if pad_token_id is not None:
        #     pad_token_id = pad_token_id.to(input_ids.device)

        model_forward = (
            self.get_compiled_call(generation_config.compile_config)
            if self._valid_auto_compile_criteria(model_kwargs, generation_config)
            else self.__call__
        )
        repetition_penalty: float = generation_config.repetition_penalty
        gen_length: int = generation_config.max_new_tokens or generation_config.max_length - input_ids.shape[1]
        temperature: float = generation_config.temperature
        mask_id: int = self.config.mask_token_id
        eos_token_id: int = self.config.eos_token_id
        slot_size: int = generation_config.slot_size
        serial_num_blocks: int = generation_config.serial_num_blocks
        slot_threshold: float = generation_config.slot_threshold
        token_threshold: float = generation_config.token_threshold
        max_speculative_slots: int = generation_config.max_speculative_slots
        for stopping_criterium in stopping_criteria:
            if isinstance(stopping_criterium, MaxLengthCriteria):
                stopping_criteria.remove(stopping_criterium)

        # ======================================================
        # INITIALIZATION PHASE
        # ======================================================
        sum_TPF = 0.0
        forward_count = 0
        device = input_ids.device

        # --- Initialize generation state ---
        gen_x, gen_pos_ids, cur_x, prompt_pos_ids, cur_attn = _init_generation_state(
            input_ids, gen_length, mask_id, batch_size, **model_kwargs
        )
        # If the prompt mask is all ones there is no padding and the attention mask is not passed downstream.
        ignore_attn_processing = cur_attn.ne(torch.zeros_like(cur_attn)).all()
        if not ignore_attn_processing:
            gen_attn = torch.ones_like(gen_x, device=device)
        # Current context: prompt tokens positions (maybe after reorder)
        cur_pos = prompt_pos_ids.clone()
        # Flag to indicate if EOS token was generated
        eos_flag = False
        # Find pos where to suppress early EOS (for FIP and FIM tasks)
        max_existing_pos = prompt_pos_ids.max(dim=-1, keepdim=True).values

        inner_length = (gen_pos_ids < max_existing_pos).sum(dim=-1).item()
        inner_blocks = []
        # Masks that lie inside the prompt (fill-in-the-middle) are filled first, then the tokens after it.
        if inner_length > 0:
            inner_blocks, _, _ = _build_blocks(inner_length, serial_num_blocks, slot_size)
        blocks, slot_size, serial_num_blocks = _build_blocks(gen_length, serial_num_blocks, slot_size, inner_length)
        blocks = inner_blocks + blocks

        # ======================================================
        # KV CACHE INITIALIZATION
        # ======================================================
        # KV cache stores key-value pairs from attention layers
        # This allows efficient generation by avoiding recomputation of past tokens
        past_key_values = None  # KV cache for autoregressive generation

        # ======================================================================
        # MAIN LOOP: iterate over blocks
        # ======================================================================
        for block in blocks:
            block_start = block["start"]
            block_end = block["end"]
            cur_slot_size = block["slot_size"]

            cur_gen_x = gen_x[:, block_start:block_end]
            cur_gen_pos_ids = gen_pos_ids[:, block_start:block_end]
            if not ignore_attn_processing:
                cur_gen_attn = gen_attn[:, block_start:block_end]

            # Reshape into slots: (batch, num_slots, slot_size)
            num_slots = cur_gen_x.numel() // cur_slot_size
            # Each slot contains cur_slot_size consecutive tokens
            slots_x = cur_gen_x.reshape(batch_size, num_slots, cur_slot_size)
            slots_pos = cur_gen_pos_ids.reshape(batch_size, num_slots, cur_slot_size)
            if not ignore_attn_processing:
                slots_attn = cur_gen_attn.reshape(batch_size, num_slots, cur_slot_size)

            # ==================================================================
            # SLOT LOOP: process slots until all are accepted
            # ==================================================================
            # Iteratively generate and verify slots within the current block
            # Continue until all slots in current block are processed
            while slots_x.numel() > 0:
                # Ensure proper shape for slot processing
                slots_x = slots_x.reshape(batch_size, -1, cur_slot_size)
                slots_pos = slots_pos.reshape(batch_size, -1, cur_slot_size)
                if not ignore_attn_processing:
                    slots_attn = slots_attn.reshape(batch_size, -1, cur_slot_size)

                # Flatten for model input: (batch_size, num_slots * slot_size)
                flat_x = slots_x.reshape(batch_size, -1)
                flat_pos = slots_pos.reshape(batch_size, -1)
                if not ignore_attn_processing:
                    flat_attn = slots_attn.reshape(batch_size, -1)

                # Replace tokens at prompt positions with actual prompt tokens
                # This should prevent overwriting prompt content with mask tokens
                # (positions of slot tokens and prompt tokens coincide only for fill-in-the-middle).
                prompt_overlap = torch.isin(flat_pos, prompt_pos_ids)
                if prompt_overlap.any():
                    flat_x[prompt_overlap] = input_ids[torch.isin(prompt_pos_ids, flat_pos)]

                # =====================================================================
                # MDM (Masked Diffusion Model) FORWARD PASS
                # =====================================================================
                # First iteration: concatenate prompt with generated slots
                # Subsequent iterations: only process generated slots (using KV cache)
                if past_key_values is None:
                    # First iteration: concatenate prompt with generated slots
                    # This builds the complete input sequence for the first forward pass
                    input_ids = torch.cat((cur_x, flat_x), dim=1)
                    input_pos = torch.cat((cur_pos, flat_pos), dim=1)
                    input_attn = None
                    if not ignore_attn_processing:
                        input_attn = torch.cat((cur_attn, flat_attn), dim=1)
                else:
                    # Subsequent iterations: only process generated slots
                    # KV cache already contains prompt context, so we only compute for new slots
                    input_ids = flat_x
                    input_pos = flat_pos
                    input_attn = None
                    if not ignore_attn_processing:
                        input_attn = flat_attn

                outputs = model_forward(
                    input_ids=input_ids,
                    position_ids=input_pos,
                    attention_mask=input_attn if not ignore_attn_processing else None,
                    past_key_values=past_key_values,
                    use_cache=True,
                    logits_to_keep=flat_x.shape[1],  # Calculate logits for the generated portion only
                )

                gen_logits = suppress_token(
                    outputs.logits, input_pos[:, -flat_x.shape[1] :], max_existing_pos, eos_token_id
                )

                # Update KV cache (cut to current context) and verify sync
                past_key_values = outputs.past_key_values
                # Mark past_key_values (Cache) for past recording, as we will need to rollback it
                past_key_values.activate_past_recording()
                past_key_values.crop(-flat_x.shape[1])
                # Verify KV cache is properly synchronized with current context
                assert cur_x.shape[-1] == past_key_values.get_seq_length()

                # ==============================================================
                # 1. DRAFT GENERATION: use MDM logits to greedily predict tokens
                # ==============================================================
                # Apply Gumbel noise for sampling (if temperature > 0)
                logits_noised = add_gumbel_noise(gen_logits, temperature=temperature)
                logits_noised = _apply_repetition_penalty(logits_noised, cur_x, repetition_penalty)

                # Get most likely tokens (argmax)
                x0_gen = torch.argmax(logits_noised, dim=-1)  # (batch_size, num_slots * slot_size)
                # Reshape to block structure: (batch_size, num_slots, slot_size)
                x0_gen_slots = x0_gen.view(batch_size, -1, cur_slot_size)

                # =====================================================================
                # CONFIDENCE ESTIMATION
                # =====================================================================
                # Calculate confidence scores for generated tokens (probability)
                x0_p = _compute_token_probabilities(gen_logits, x0_gen)

                # Reshape to block structure
                x0_p_slots = x0_p.view(batch_size, -1, cur_slot_size)
                # The first token's probability represents the slot's overall confidence
                # Using only the first token as slot confidence is a simplification
                # that assumes the first token is representative of the slot's quality
                slot_conf = x0_p_slots[:, :, 0]  # (bsz, num_slots)  # first token = slot confidence

                # =====================================================================
                # SLOT SELECTION: Identify confident slots
                # =====================================================================
                # Identify confident slots based on slot_threshold
                # Only slots with confidence above threshold are considered for acceptance
                # Select confident slots
                is_confident = slot_conf > slot_threshold
                # CRITICAL SAFETY MECHANISM:
                # If no slots are confident enough, select the most confident one
                # This ensures we always have at least one slot to process
                # Without this, generation could stall entirely
                # But with no upper limit there is high risk of OutOfMemory errors later
                counts_slot = (
                    is_confident.sum(dim=1).clamp(min=1, max=max_speculative_slots).item()
                    if max_speculative_slots > 0
                    else is_confident.sum(dim=1).clamp(min=1).item()
                )
                _, topk_indices = torch.topk(slot_conf.squeeze(0), k=counts_slot)
                # Choose slot (sort indices for consistent processing order)
                topk_indices, _ = torch.sort(topk_indices)

                # Extract chosen slots for further processing
                chosen_slots = x0_gen_slots[0, topk_indices, :]
                chosen_pos = slots_pos[0, topk_indices, :]
                chosen_probs_draft = x0_p_slots[0, topk_indices, :]

                # ==============================================================
                # 2. VERIFY: single AR forward pass over chosen slots
                # ==============================================================
                # Use KV cache to efficiently verify the draft tokens
                # This is the key efficiency gain: verify multiple slots with one forward pass
                verify_probs, _ = _verify_and_update_probs(
                    model=model_forward,
                    input_ids=chosen_slots.reshape(1, -1),
                    position_ids=chosen_pos.reshape(1, -1),
                    attention_mask=torch.hstack((cur_attn, torch.ones_like(chosen_slots.reshape(1, -1))))
                    if not ignore_attn_processing
                    else None,
                    past_key_values=past_key_values,
                    cur_x=cur_x,
                    temperature=temperature,
                    repetition_penalty=repetition_penalty,
                )
                # Update slot probabilities with AR verification
                # Keep first token probability from draft (already computed),
                # update rest from verification to ensure consistency
                chosen_probs = chosen_slots.new_zeros(chosen_slots.shape, dtype=torch.float)
                # Keep draft probability for first token (more reliable as it's from the
                # full-context MDM pass). Update the rest with AR verification.
                chosen_probs[:, 0] = chosen_probs_draft[:, 0]
                chosen_probs[:, 1:] = verify_probs.reshape(-1, cur_slot_size)[:, 1:]

                # ==============================================================
                # 3. Phase A: Try to accept complete slots
                # ==============================================================
                result = _accept_verified_prefix(
                    chosen_slots,
                    chosen_pos,
                    chosen_probs,
                    topk_indices,
                    cur_x,
                    cur_pos,
                    cur_attn,
                    outputs.past_key_values,
                    x0_gen,
                    flat_pos,
                    cur_slot_size,
                    slots_x.shape[1],
                    token_threshold,
                    eos_token_id,
                    mask_id,
                    device,
                    stopping_criteria,
                    logits_processor,
                    ignore_attn_processing,
                )
                if result is not None:  # prefix_slot_tag analog (except len(remain_indices)>0)
                    sum_TPF += result["sum_TPF_add"]
                    forward_count += result["forward_count_add"]
                    eos_flag = result["eos_found"]
                    cur_x = result["cur_x"]
                    cur_pos = result["cur_pos"]
                    cur_attn = result["cur_attn"]
                    indices_to_remove = result["indices_to_remove"]
                    past_key_values = result["past_key_values"]
                    topk_indices = result["topk_indices"]
                    prefix_slot_tag = result["prefix_slot_tag"]

                if prefix_slot_tag:
                    # UPDATE MASKS: Remove accepted slots from future processing
                    slots_x, slots_pos = _remove_accepted_slots(slots_x, slots_pos, indices_to_remove)
                    continue  # Reiterate with remaining slots

                else:
                    # No slots were accepted in prefix phase, update KV cache for next iteration
                    past_key_values = outputs.past_key_values
                    past_key_values.crop(-chosen_slots.reshape(1, -1).shape[1])
                    assert cur_x.shape[-1] == past_key_values.get_seq_length()

                # ==============================================================
                # 4. Phase B: Speculative refinement for remaining tokens
                # ==============================================================
                refine_result = _speculative_refinement(
                    chosen_slots,
                    chosen_pos,
                    chosen_probs,
                    topk_indices,
                    cur_x,
                    cur_attn,
                    past_key_values,
                    cur_slot_size,
                    counts_slot,
                    token_threshold,
                    eos_token_id,
                    mask_id,
                    repetition_penalty,
                    model_forward,
                    device,
                    batch_size,
                    max_existing_pos,
                    stopping_criteria,
                    logits_processor,
                    ignore_attn_processing,
                )

                sum_TPF += refine_result["sum_TPF_add"]
                forward_count += refine_result["forward_count_add"]

                kept_tokens = refine_result["kept_tokens"]
                kept_pos_ids = refine_result["kept_pos_ids"]
                past_key_values = refine_result["past_key_values"]

                # =====================================================================
                # APPEND ACCEPTED TOKENS: To current context
                # =====================================================================
                # Append accepted tokens to current context
                # These tokens are now verified and will form the basis for next iteration
                cur_x = torch.cat((cur_x, kept_tokens), dim=1)
                cur_pos = torch.cat((cur_pos, kept_pos_ids), dim=1)
                if not ignore_attn_processing:
                    cur_attn = torch.cat((cur_attn, torch.ones_like(kept_tokens)), dim=1)

                # Verify KV cache is properly synchronized
                assert cur_x.shape[-1] == past_key_values.get_seq_length()

                eos_in_loop = refine_result["eos_found"]
                first_eos_slot_idx = refine_result["first_eos_slot_idx"]
                accepted_indices = set(refine_result["topk_indices"].tolist())

                if eos_in_loop:
                    accepted_indices.update(range(first_eos_slot_idx, slots_x.shape[1]))
                    eos_flag = True

                # =====================================================================
                # REMOVE ACCEPTED Slots: From the mask for next iteration
                # =====================================================================
                slots_x, slots_pos = _remove_accepted_slots(slots_x, slots_pos, accepted_indices)

            if eos_flag:
                break

        # =====================================================================
        # FINALIZE: Reorder tokens by position and compute efficiency metric
        # =====================================================================
        # Reorder tokens by position (they might be out of order due to masking)
        _, reorder_idx = torch.sort(cur_pos, dim=-1)
        x = torch.gather(cur_x, dim=-1, index=reorder_idx)

        # Compute average tokens per forward pass (efficiency metric)
        # TPF (Tokens Per Forward) measures generation efficiency
        # Higher TPF = more efficient generation (more tokens per model forward pass)
        # A good speculative decoding implementation should have TPF > 1
        TPF = sum_TPF / max(forward_count, 1)

        if streamer is not None:
            streamer.end()

        if return_dict_in_generate:
            cache = None
            if any(cache_key in model_kwargs for cache_key in ALL_CACHE_NAMES):
                cache_key = next(cache_key for cache_key in ALL_CACHE_NAMES if cache_key in model_kwargs)
                cache = model_kwargs[cache_key]

            return ZaryaGenerationOutput(
                sequences=x,
                past_key_values=cache,
                tokens_per_forward=TPF,
            )
        else:
            return x

    @torch.no_grad()
    def generate(
        self,
        inputs: Optional[torch.Tensor] = None,
        generation_config: Optional[ZaryaGenerationConfig] = None,
        logits_processor: Optional[LogitsProcessorList] = None,
        stopping_criteria: Optional[StoppingCriteriaList] = None,
        prefix_allowed_tokens_fn: Optional[Callable[[int, torch.Tensor], list[int]]] = None,
        synced_gpus: Optional[bool] = None,
        assistant_model: Optional["PreTrainedModel"] = None,
        streamer: Optional["BaseStreamer"] = None,
        negative_prompt_ids: Optional[torch.Tensor] = None,
        negative_prompt_attention_mask: Optional[torch.Tensor] = None,
        custom_generate: Optional[Union[str, Callable]] = None,
        **kwargs,
    ) -> Union[GenerateOutput, torch.LongTensor]:
        r"""

        Generates sequences of token ids for models with a language modeling head.

        <Tip warning={true}>

        Most generation-controlling parameters are set in `generation_config` which, if not passed, will be set to the
        model's default generation configuration. You can override any `generation_config` by passing the corresponding
        parameters to generate(), e.g. `.generate(inputs, num_beams=4, do_sample=True)`.

        For an overview of generation strategies and code examples, check out the [following
        guide](../generation_strategies).

        </Tip>

        Parameters:
            inputs (`torch.Tensor` of varying shape depending on the modality, *optional*):
                The sequence used as a prompt for the generation or as model inputs to the encoder. If `None` the
                method initializes it with `bos_token_id` and a batch size of 1. For decoder-only models `inputs`
                should be in the format of `input_ids`. For encoder-decoder models *inputs* can represent any of
                `input_ids`, `input_values`, `input_features`, or `pixel_values`.
            generation_config ([`~generation.GenerationConfig`], *optional*):
                The generation configuration to be used as base parametrization for the generation call. `**kwargs`
                passed to generate matching the attributes of `generation_config` will override them. If
                `generation_config` is not provided, the default will be used, which has the following loading
                priority: 1) from the `generation_config.json` model file, if it exists; 2) from the model
                configuration. Please note that unspecified parameters will inherit [`~generation.GenerationConfig`]'s
                default values, whose documentation should be checked to parameterize generation.
            logits_processor (`LogitsProcessorList`, *optional*):
                Custom logits processors that complement the default logits processors built from arguments and
                generation config. If a logit processor is passed that is already created with the arguments or a
                generation config an error is thrown. This feature is intended for advanced users.
            stopping_criteria (`StoppingCriteriaList`, *optional*):
                Custom stopping criteria that complements the default stopping criteria built from arguments and a
                generation config. If a stopping criteria is passed that is already created with the arguments or a
                generation config an error is thrown. If your stopping criteria depends on the `scores` input, make
                sure you pass `return_dict_in_generate=True, output_scores=True` to `generate`. This feature is
                intended for advanced users.
            prefix_allowed_tokens_fn (`Callable[[int, torch.Tensor], list[int]]`, *optional*):
                If provided, this function constraints the beam search to allowed tokens only at each step. If not
                provided no constraint is applied. This function takes 2 arguments: the batch ID `batch_id` and
                `input_ids`. It has to return a list with the allowed tokens for the next generation step conditioned
                on the batch ID `batch_id` and the previously generated tokens `inputs_ids`. This argument is useful
                for constrained generation conditioned on the prefix, as described in [Autoregressive Entity
                Retrieval](https://huggingface.co/papers/2010.00904).
            synced_gpus (`bool`, *optional*):
                Whether to continue running the while loop until max_length. Unless overridden, this flag will be set
                to `True` if using `FullyShardedDataParallel` or DeepSpeed ZeRO Stage 3 with multiple GPUs to avoid
                deadlocking if one GPU finishes generating before other GPUs. Otherwise, defaults to `False`.
            assistant_model (`PreTrainedModel`, *optional*):
                An assistant model that can be used to accelerate generation. The assistant model must have the exact
                same tokenizer. The acceleration is achieved when forecasting candidate tokens with the assistant model
                is much faster than running generation with the model you're calling generate from. As such, the
                assistant model should be much smaller.
            streamer (`BaseStreamer`, *optional*):
                Streamer object that will be used to stream the generated sequences. Generated tokens are passed
                through `streamer.put(token_ids)` and the streamer is responsible for any further processing.
            negative_prompt_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
                The negative prompt needed for some processors such as CFG. The batch size must match the input batch
                size. This is an experimental feature, subject to breaking API changes in future versions.
            negative_prompt_attention_mask (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
                Attention_mask for `negative_prompt_ids`.
            custom_generate (`str` or `Callable`, *optional*):
                One of the following:
                - `str` (Hugging Face Hub repository name): runs the custom `generate` function defined at
                  `custom_generate/generate.py` in that repository instead of the standard `generate` method. The
                  repository fully replaces the generation logic, and the return type may differ.
                - `str` (local repository path): same as above but from a local path. Local directories also
                  require `trust_remote_code=True` because the local `custom_generate/generate.py` is executed.
                - `Callable`: `generate` will perform the usual input preparation steps, then call the provided callable to
                  run the decoding loop.
                For more information, see [the docs](../../generation_strategies#custom-generation-methods).
            kwargs (`dict[str, Any]`, *optional*):
                Ad hoc parametrization of `generation_config` and/or additional model-specific kwargs that will be
                forwarded to the `forward` function of the model. If the model is an encoder-decoder model, encoder
                specific kwargs should not be prefixed and decoder specific kwargs should be prefixed with *decoder_*.

        Return:
            [`~utils.ModelOutput`] or `torch.LongTensor`: A [`~utils.ModelOutput`] (if `return_dict_in_generate=True`
            or when `config.return_dict_in_generate=True`) or a `torch.LongTensor`.

                If the model is *not* an encoder-decoder model (`model.config.is_encoder_decoder=False`), the possible
                [`~utils.ModelOutput`] types are:

                    - [`~generation.GenerateDecoderOnlyOutput`],
                    - [`~generation.GenerateBeamDecoderOnlyOutput`]

                If the model is an encoder-decoder model (`model.config.is_encoder_decoder=True`), the possible
                [`~utils.ModelOutput`] types are:

                    - [`~generation.GenerateEncoderDecoderOutput`],
                    - [`~generation.GenerateBeamEncoderDecoderOutput`]

        Zarya-specific behavior (the body is `GenerationMixin.generate` adapted for this model):
            - The decoding algorithm is chosen only by `generation_config.slotted_generation`:
              `True` calls `generate_slotted` once per batch row and pads the rows with `pad_token_id`;
              `False` calls `generate_samples` on the batch padded with `mask_token_id` up to `max_length`.
            - `logits_processor`, `prefix_allowed_tokens_fn`, `assistant_model` and a callable `custom_generate`
              are not used by these two loops; beam-style decoding is not implemented for them.
            - A provided all-ones attention mask is dropped (set to `None`) before generation, so the MDM branch
              cannot read it back from `model_kwargs`; the slotted loop treats it as "no padding".
            - `self.generation_config` is overwritten with the prepared config; the previous one is kept in
              `self.generation_config_default`.
            - In slotted mode the returned sequences are prompt + generated tokens, cut at the first EOS, and
              `tokens_per_forward` (when `return_dict_in_generate=True`) is the mean over the batch.
        """
        # 0.a. If requested, load an arbitrary generation recipe from the Hub and run it instead
        trust_remote_code = kwargs.pop("trust_remote_code", None)

        if custom_generate is not None and isinstance(custom_generate, str):
            # Get all `generate` arguments in a single variable. Custom functions are responsible for handling them:
            # they receive the same inputs as `generate`, with `model` instead of `self` and excluding the arguments to
            # trigger the custom generation. They can access to methods from `GenerationMixin` through `model`.
            global_keys_to_exclude = {
                "self",
                "kwargs",
                "global_keys_to_exclude",
                "trust_remote_code",
                "custom_generate",
            }
            generate_arguments = {key: value for key, value in locals().items() if key not in global_keys_to_exclude}
            generate_arguments.update(kwargs)

            custom_generate_function = self.load_custom_generate(
                custom_generate, trust_remote_code=trust_remote_code, **kwargs
            )
            return custom_generate_function(model=self, **generate_arguments)

        # 0.b. If requested, switched to continuous batching generation
        if kwargs.get("cache_implementation") == "paged":
            logger.warning(
                "Detected cache_implementation=paged: switching to continuous batching. You should consider using "
                "generate_batch directly instead."
            )

            # generate_batch expects a list of lists of ints, so we create it from the inputs or input_ids
            inputs = inputs if inputs is not None else kwargs.get("input_ids")
            if inputs is None:
                raise ValueError("inputs or input_ids must be provided for CB generation.")

            if inputs.dim() == 1:
                inputs = inputs.unsqueeze(0).tolist()
            elif inputs.dim() == 2:
                inputs = inputs.tolist()
            else:
                raise ValueError(f"inputs must be a 1D or 2D tensor, got {inputs.dim() = }")

            # some arguments are not supported for continuous batching
            if stopping_criteria is not None:
                raise NotImplementedError(
                    f"stopping_criteria is not supported for continuous batching. Got {stopping_criteria = }"
                )
            if prefix_allowed_tokens_fn is not None:
                raise NotImplementedError(
                    f"prefix_allowed_tokens_fn is not supported for continuous batching. Got {prefix_allowed_tokens_fn = }"
                )
            if assistant_model is not None:
                raise NotImplementedError(
                    f"assistant_model is not supported for continuous batching. Got {assistant_model = }"
                )
            if streamer is not None:
                raise NotImplementedError(f"streaming is not supported for continuous batching. Got {streamer = }")
            if negative_prompt_ids is not None:
                raise NotImplementedError(
                    f"negative_prompt_ids is not supported for continuous batching. Got {negative_prompt_ids = }"
                )
            if negative_prompt_attention_mask is not None:
                raise NotImplementedError(
                    f"negative_prompt_attention_mask is not supported for continuous batching. Got {negative_prompt_attention_mask = }"
                )

            # others are ignored
            if synced_gpus is not None:
                logger.warning(f"synced_gpus is ignored for continuous batching. Got {synced_gpus = }")
            num_beams = kwargs.get("num_beams", 1)
            if num_beams > 1:
                logger.warning(f"num_beams is not supported for continuous batching yet. Got {num_beams = }. ")

            # switch to CB
            outputs = self.generate_batch(
                inputs=inputs,
                generation_config=self._prepare_generation_config(generation_config, **kwargs)[0],
                **kwargs,
            )
            sequences = [
                outputs[f"req_{i}"].prompt_ids + outputs[f"req_{i}"].generated_tokens for i in range(len(outputs))
            ]

            # To use the same indexing (outputs[0]) as the regular generate method, we unsqueeze the tensor
            sequences_as_tensor = torch.tensor(sequences, dtype=torch.long, device=self.device)
            sequences_as_tensor = sequences_as_tensor.unsqueeze(0)
            return sequences_as_tensor

        # 1. Handle `generation_config` and kwargs that might update it, and validate the `.generate()` call
        generation_mode_kwargs = self._extract_generation_mode_kwargs(
            custom_generate, kwargs, synced_gpus, assistant_model, streamer
        )

        # Check length values before updating the config with defaults. We'll use it later to define the final min/max length (# 6)
        has_default_max_length = (
            kwargs.get("max_length") is None
            and (generation_config is None or generation_config.max_length is None)
            and self.generation_config.max_length is None
        )
        has_default_min_length = (
            kwargs.get("min_length") is None
            and (generation_config is None or generation_config.min_length is None)
            and self.generation_config.min_length is None
        )

        # priority: `generation_config` argument > `model.generation_config` (the default generation config)
        generation_config, model_kwargs = self._prepare_generation_config(generation_config, **kwargs)

        generation_mode = generation_config.get_generation_mode(assistant_model)
        deprecated_mode_repo = self._get_deprecated_gen_repo(generation_mode, trust_remote_code, custom_generate)

        if isinstance(custom_generate, Callable):
            decoding_method = custom_generate

        self._validate_model_kwargs(model_kwargs.copy())

        # 2. Set generation parameters if not already defined
        logits_processor = logits_processor if logits_processor is not None else LogitsProcessorList()
        stopping_criteria = stopping_criteria if stopping_criteria is not None else StoppingCriteriaList()

        accepts_attention_mask = "attention_mask" in set(inspect.signature(self.forward).parameters.keys())
        requires_attention_mask = "encoder_outputs" not in model_kwargs
        kwargs_has_attention_mask = model_kwargs.get("attention_mask", None) is not None

        # 3. Define model inputs
        # inputs_tensor has to be defined
        # model_input_name is defined if model-specific keyword input is passed
        # otherwise model_input_name is None
        # all model-specific keyword inputs are removed from `model_kwargs`
        inputs_tensor, model_input_name, model_kwargs = self._prepare_model_inputs(
            inputs, generation_config.bos_token_id, model_kwargs
        )
        batch_size = inputs_tensor.shape[0]

        device = inputs_tensor.device
        self._prepare_special_tokens(generation_config, kwargs_has_attention_mask, device=device, batch_size=batch_size)

        # decoder-only models must use left-padding for batched generation.
        if not self.config.is_encoder_decoder:
            # If `input_ids` was given, check if the last id in any sequence is `pad_token_id`
            # Note: If using, `inputs_embeds` this check does not work, because we want to be more hands-off.
            if generation_config._pad_token_tensor is not None and batch_size > 1 and len(inputs_tensor.shape) == 2:
                # When an attention mask is provided, use it to detect right-padding (more reliable than
                # checking token ids, which can produce false positives when pad_token_id == eos_token_id
                # or pad_token_id == bos_token_id, as is the case for Qwen3 and other models).
                attention_mask = model_kwargs.get("attention_mask", None)
                if attention_mask is not None and attention_mask.shape == inputs_tensor.shape:
                    # Right-padding means there are zeros (masked positions) at the end of some sequences
                    has_right_padding = torch.any(attention_mask[:, -1] == 0).item()
                else:
                    # Fallback: check if the last token is a pad token (original heuristic)
                    has_right_padding = torch.sum(inputs_tensor[:, -1] == generation_config._pad_token_tensor) > 0
                if has_right_padding:
                    logger.warning(
                        "A decoder-only architecture is being used, but right-padding was detected! For correct "
                        "generation results, please set `padding_side='left'` when initializing the tokenizer."
                    )

        # 4. Define other model kwargs
        # decoder-only models with inputs_embeds forwarding must use caching (otherwise we can't detect whether we are
        # generating the first new token or not, and we only want to use the embeddings for the first new token)
        if not self.config.is_encoder_decoder and model_input_name == "inputs_embeds":
            generation_config.use_cache = True

        if not kwargs_has_attention_mask and not self.config.is_encoder_decoder and accepts_attention_mask:
            model_kwargs["attention_mask"] = self._prepare_attention_mask_for_generation(
                inputs_tensor, generation_config, model_kwargs
            )
        elif kwargs_has_attention_mask:
            if model_input_name == "input_ids" and len(model_kwargs["attention_mask"].shape) > 2:
                raise ValueError("`attention_mask` passed to `generate` must be 2D.")

        kwargs_has_position_ids = model_kwargs.get("position_ids", None) is not None
        accepts_position_ids = "position_ids" in set(inspect.signature(self.forward).parameters.keys())
        if not kwargs_has_position_ids and accepts_position_ids and not self.config.is_encoder_decoder:
            model_kwargs["position_ids"] = self._prepare_position_ids_for_generation(inputs_tensor, model_kwargs)

        # We can drop the mask altogether if it's all 1s, i.e. no padding, to make downstream attention mask creation and inference
        # faster (we will never have padding). Note that we cannot drop it earlier, as position_ids creation absolutely needs to check
        # the mask even if it's only 1s, in case we restart from an existing cache and only new sequence input_ids
        # NOTE: The only exception is FA under static caches: it needs this information to unpad out invalid kv entries
        using_static_cache = generation_config.cache_implementation == "static" or isinstance(
            model_kwargs.get("past_key_values"), StaticCache
        )
        if (
            not self.config.is_encoder_decoder
            and accepts_attention_mask
            and not (is_flash_attention_requested(self.config) and using_static_cache)
            and (model_kwargs["attention_mask"] == 1).all()
        ):
            # Record the length to slice correctly in `_prefill` if restarting from existing Cache
            generation_config._mask_length = model_kwargs["attention_mask"].shape[1]
            model_kwargs["attention_mask"] = None

        # 5. Prepare `input_ids` which will be used for auto-regressive generation
        input_ids = inputs_tensor if model_input_name == "input_ids" else model_kwargs.pop("input_ids")

        # Expand inputs depending on the generation mode
        input_ids, model_kwargs = self._expand_inputs_for_generation(
            input_ids=input_ids,
            expand_size=max(generation_config.num_beams, generation_config.num_return_sequences),
            is_encoder_decoder=self.config.is_encoder_decoder,
            **model_kwargs,
        )

        if generation_config.token_healing:
            input_ids = self.heal_tokens(input_ids, generation_mode_kwargs.get("tokenizer"))

        if streamer is not None:
            streamer.put(input_ids.cpu())

        # 6. Prepare `max_length` depending on other stopping criteria.
        input_ids_length = input_ids.shape[1]
        generation_config = self._prepare_generated_length(
            generation_config=generation_config,
            has_default_max_length=has_default_max_length,
            has_default_min_length=has_default_min_length,
            model_input_name=model_input_name,
            inputs_tensor=inputs_tensor,
            input_ids_length=input_ids_length,
        )

        # If the model supports `logits_to_keep` in forward(), set it to 1 to avoid computing the whole
        # logit matrix. This can save a lot of memory during the first forward pass. Note that assisted decoding
        # dynamically overrides this value as it can need more than the last token logits
        if self._supports_logits_to_keep() and "logits_to_keep" not in model_kwargs:
            model_kwargs["logits_to_keep"] = 1

        self._validate_generated_length(generation_config, input_ids_length, has_default_max_length)

        # 7. Prepare the cache.
        # - `model_kwargs` may be updated in place with a cache as defined by the parameters in `generation_config`.
        # - different models have a different cache name expected by the model (default = "past_key_values")
        # - `max_length`, prepared above, is used to determine the maximum cache length
        max_cache_length = generation_config.max_length - 1
        if (
            inputs_tensor.shape[1] != input_ids_length
            and model_input_name == "inputs_embeds"
            and not self.config.is_encoder_decoder
        ):
            max_cache_length += inputs_tensor.shape[1]
        try:  # transformers 4.56
            self._prepare_cache_for_generation(
                generation_config, model_kwargs, assistant_model, batch_size, max_cache_length
            )
        except TypeError:  # transformers 4.55
            self._prepare_cache_for_generation(
                generation_config, model_kwargs, assistant_model, batch_size, max_cache_length, device
            )

        # Inputs on CPU are supported: `prepare_inputs_for_generation` moves them to the model device before each forward
        if self.device.type != input_ids.device.type and input_ids.device.type != "cpu":
            warnings.warn(
                "You are calling .generate() with the `input_ids` being on a device type different"
                f" than your model's device. `input_ids` is on {input_ids.device.type}, whereas the model"
                f" is on {self.device.type}. You may experience unexpected behaviors or slower generation."
                " Please make sure that you have put `input_ids` to the"
                f" correct device by calling for example input_ids = input_ids.to('{self.device.type}') before"
                " running `.generate()`.",
                UserWarning,
            )

        # 8. Prepare logits processors and stopping criteria
        prepared_logits_processor = self._get_logits_processor(
            generation_config=generation_config,
            input_ids_seq_length=input_ids_length,
            encoder_input_ids=inputs_tensor,
            prefix_allowed_tokens_fn=prefix_allowed_tokens_fn,
            logits_processor=logits_processor,
            device=inputs_tensor.device,
            model_kwargs=model_kwargs,
            negative_prompt_ids=negative_prompt_ids,
            negative_prompt_attention_mask=negative_prompt_attention_mask,
        )
        prepared_stopping_criteria = self._get_stopping_criteria(
            generation_config=generation_config,
            stopping_criteria=stopping_criteria,
            tokenizer=generation_mode_kwargs.get("tokenizer"),
        )

        # Set model_kwargs `use_cache` so we can use it later in forward runs
        model_kwargs["use_cache"] = generation_config.use_cache

        self.generation_config_default = deepcopy(self.generation_config)
        self.generation_config = generation_config

        # Slotted mode: one row at a time through `generate_slotted`, rows padded at the end.
        if self.generation_config.slotted_generation:
            samples = []
            tpfs = []
            for idx in range(input_ids.shape[0]):
                model_kwargs_inner = {
                    key: (
                        value[idx].unsqueeze(0)
                        if key in {"attention_mask", "position_ids"} and value is not None
                        else value
                    )
                    for key, value in model_kwargs.items()
                }
                result = self.generate_slotted(
                    self,
                    input_ids=input_ids[idx].unsqueeze(0),
                    logits_processor=prepared_logits_processor,
                    stopping_criteria=prepared_stopping_criteria,
                    generation_config=generation_config,
                    **model_kwargs_inner,
                )
                if generation_config.return_dict_in_generate:
                    sample = result.sequences
                    tpf = result.tokens_per_forward
                    tpfs.append(tpf)
                else:
                    sample = result
                samples.append(sample.squeeze(0))

            samples = pad_sequence(
                samples, batch_first=True, padding_value=self.generation_config.pad_token_id or self.config.pad_token_id
            )
            if generation_config.return_dict_in_generate:
                result.sequences = samples
                result.tokens_per_forward = torch.tensor(tpfs).mean().item()
            else:
                result = samples

        else:
            # MDM mode: pad the batch with mask tokens up to `max_length` and unmask them in `generate_samples`.
            result = self.generate_samples(
                torch.cat(
                    (
                        input_ids,
                        self.config.mask_token_id
                        * torch.ones(
                            (input_ids.shape[0], self.generation_config.max_length - input_ids.shape[1]),
                            # self.config.mask_token_id,
                            device=input_ids.device,
                            dtype=input_ids.dtype,
                        ),
                    ),
                    dim=1,
                ),
                torch.cat(
                    (
                        model_kwargs["attention_mask"],
                        torch.ones(
                            model_kwargs["attention_mask"].shape[0],
                            self.generation_config.max_length - input_ids.shape[1],
                            device=model_kwargs["attention_mask"].device,
                            dtype=model_kwargs["attention_mask"].dtype,
                        ),
                    ),
                    dim=1,
                ),
                sequential_phase_only=self.generation_config.sequential_phase_only,
                diffusion_phase_only=self.generation_config.diffusion_phase_only,
            )

        return result


# Register the model so that it is available for transformer pipelines, auto-loading, etc.
# (`ZaryaConfig` is also registered with `AutoConfig` at the end of `configuration.py`.)
ZaryaConfig.register_for_auto_class()
Zarya.register_for_auto_class("AutoModel")
Zarya.register_for_auto_class("AutoModelForCausalLM")
Zarya.register_for_auto_class("AutoModelForMaskedLM")
AutoConfig.register(ZaryaConfig.model_type, ZaryaConfig)
AutoModel.register(ZaryaConfig, Zarya)
