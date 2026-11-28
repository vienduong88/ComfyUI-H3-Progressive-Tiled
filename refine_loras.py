"""Execution-scoped adapters for the final refinement pass."""
from copy import copy

import nodes


def apply_refine_loras(guider, sharp_enabled=False, sharp_lora="", sharp_strength=1.0,
                       ic_enabled=False, ic_lora="", ic_strength=1.0):
    model = guider.model_patcher
    adapters = ((sharp_enabled, sharp_strength, "OpenH3ICSharp", sharp_lora),
                (ic_enabled, ic_strength, "OpenH3ICApply", ic_lora))
    for enabled, strength, node_id, filename in adapters:
        if not enabled or strength == 0:
            continue
        loader = nodes.NODE_CLASS_MAPPINGS.get(node_id)
        if loader is None:
            raise RuntimeError("Refine LMS Sharp / IC requires ComfyUI-OpenH3-IC. Install it and restart ComfyUI.")
        model = loader.execute(model, filename, strength).result[0]
    if model is guider.model_patcher:
        return guider
    result = copy(guider)
    result.model_patcher = model
    result.model_options = model.model_options
    return result
