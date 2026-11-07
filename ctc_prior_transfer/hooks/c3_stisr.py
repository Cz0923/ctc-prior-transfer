"""C3-STISR callback hook for external linguistic-prior inputs."""
from .base import KeyedPromptProvider, to_device


def replace_linguistic_prior(provider, keys, prompt_converter):
    """Return the replacement linguistic prior for one keyed C3 batch."""
    return to_device(provider, keys, prompt_converter)


def run_with_prior(infer_c3, provider, keys, prompt_converter, *args, **kwargs):
    prompt = replace_linguistic_prior(provider, keys, prompt_converter)
    return infer_c3(*args, linguistic_prior=prompt, **kwargs)
