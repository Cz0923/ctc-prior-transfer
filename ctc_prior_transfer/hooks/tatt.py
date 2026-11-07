"""TATT forward adapter; import TATT from its official checkout at runtime."""
from .base import KeyedPromptProvider, to_device


def forward_with_prompt(model, lr_tensor, keys, provider, prompt_converter):
    prompt_tensor = to_device(provider, keys, prompt_converter)
    return model(lr_tensor, prompt_tensor)


def install_prompt_replacement(module, provider, prompt_converter, function_name="r0_prompt"):
    """Replace only the prompt-producing entrypoint used by the external runner."""
    original = getattr(module, function_name)

    def replacement(mission, recognizer, lr_tensor, keys=None):
        if keys is None:
            raise ValueError("batch keys are required for keyed prompt replacement")
        return to_device(provider, keys, prompt_converter), None

    setattr(module, function_name, replacement)
    return lambda: setattr(module, function_name, original)
