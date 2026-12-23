from transformers.generation.configuration_utils import GenerationConfig
from transformers.utils import logging

logger = logging.get_logger(__name__)


class ZaryaGenerationConfig(GenerationConfig):
    """`GenerationConfig` extended with the fields read by `Zarya.generate` / `generate_samples`.

    Fields (all read by `modeling.py`):
        ignore_noise_schedule: skip the noise schedule and spread `alpha_0 * masked` unmaskings evenly over
            the steps.
        T: number of diffusion steps (`<= 0` means an automatic count based on `Zarya.auto_unmask`).
        use_float64: compute MDM logits / noise in float64.
        sequential_phase_only: unmask one token at a time, left to right.
        diffusion_phase_only: unmask the remaining tokens in the last diffusion step.
        unmask_probs_coef: multiplier of the per-step unmasking probability.
        slot_size: number of tokens per slot in slotted generation.
        serial_num_blocks: number of serial blocks in slotted generation.
        slot_threshold: minimum probability of the first token of a slot to select the slot.
        token_threshold: minimum probability for a token to be accepted during verification.
        slotted_generation: generate using slotted decoding algorithm if True (default), and using MDM-like inference otherwise.
        max_speculative_slots: optional upper limit for slots number for parallel processing during slotted generation
          (helps to reduce OutOfMemory errors).

    The standard fields (`max_new_tokens`, `do_sample`, `eos_token_id`, `temperature`,
    `top_p`, `repetition_penalty`, ...) are inherited from `GenerationConfig`.
    """

    model_type = "zarya"
    ignore_noise_schedule: bool = False

    def __init__(self, **kwargs):
        """Build the config from `kwargs`.

        Args:
            **kwargs: standard `GenerationConfig` fields plus the Zarya-specific fields listed in the class
                docstring (defaults are applied when a field is missing).

        Returns:
            None. `validate(strict=True)` is called at the end, so invalid values raise an exception.
        """
        super().__init__(**kwargs)
        self.ignore_noise_schedule: bool = kwargs.pop("ignore_noise_schedule", False)
        self.T: int = kwargs.pop("T", 1000)
        self.use_float64: bool = kwargs.pop("use_float64", False)
        self.sequential_phase_only: bool = kwargs.pop("sequential_phase_only", False)
        self.diffusion_phase_only: bool = kwargs.pop("diffusion_phase_only", False)
        self.unmask_probs_coef: float = kwargs.pop("unmask_probs_coef", 1)
        self.slot_size: int = kwargs.pop("slot_size", 16)
        self.serial_num_blocks: int = kwargs.pop("serial_num_blocks", 1)
        self.slot_threshold: float = kwargs.pop("slot_threshold", 0.9)
        self.token_threshold: float = kwargs.pop("token_threshold", 0.3)
        self.slotted_generation: bool = kwargs.pop("slotted_generation", True)
        self.max_speculative_slots: int = kwargs.pop("max_speculative_slots", -1)

        # Validate the values of the attributes
        self.validate(strict=True)


__all__ = ["ZaryaGenerationConfig"]
