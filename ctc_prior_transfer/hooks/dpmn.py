"""DPMN callback hook for the external model's prior-producing stage."""
from .base import KeyedPromptProvider, to_device


def replace_prior(provider, keys, prompt_converter):
    """Return the prompt tensor for the requested DPMN batch keys.

    The caller injects this result at the model's prior input and leaves all
    DPMN modules and weights in the separately installed upstream checkout.
    """
    return to_device(provider, keys, prompt_converter)


def run_with_prior(infer_prior, provider, keys, prompt_converter, *args, **kwargs):
    prompt = replace_prior(provider, keys, prompt_converter)
    return infer_prior(*args, prompt=prompt, **kwargs)
