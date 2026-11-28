const defaults = {
    enable_stage2: true,
    stage2_tiled: false,
    stage2_tile_width: 1024,
    stage2_tile_height: 576,
    enable_refine: true,
    refine_tiled: true,
};

export function installStageControls(node) {
    const get = (name) => node.widgets.find((widget) => widget.name === name);
    const first = node.widgets.findIndex((widget) => widget.name === "enable_stage2");
    const configured = node.onConfigure;
    node.properties ??= {};
    node.properties.h3_stage_controls_version = 1;
    node.onConfigure = function (info, ...args) {
        const result = configured?.call(this, info, ...args);
        // Old workflows have the saved-preset selector and button values here.
        const oldSaved = info?.widgets_values?.[first];
        const oldLayout = !info?.properties?.h3_stage_controls_version &&
            (typeof oldSaved === "string" || (info?.widgets_values?.length ?? 0) <= first);
        if (oldLayout && typeof oldSaved === "string" && get("saved_preset")) {
            get("saved_preset").value = oldSaved;
        }
        for (const [name, fallback] of Object.entries(defaults)) {
            const widget = get(name);
            if (!widget) continue;
            const value = widget.value;
            const valid = typeof fallback === "boolean" ? typeof value === "boolean" :
                typeof value === "number" && Number.isInteger(value) && value >= 32 && value <= 8192;
            if (oldLayout || !valid) widget.value = fallback;
        }
        node.properties ??= {};
        node.properties.h3_stage_controls_version = 1;
        return result;
    };
}
