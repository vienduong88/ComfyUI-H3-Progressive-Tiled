import { installLayout } from "./layout.js";
import { installStageControls } from "./stage_controls.js";
import { app } from "../../scripts/app.js";

const presets = await fetch(new URL("./presets.json", import.meta.url)).then((r) => {
    if (!r.ok) throw new Error("Unable to load H3 Progressive presets");
    return r.json();
});

app.registerExtension({
    name: "H3Progressive.Presets",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "H3ProgressiveTiledSampler") return;
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function (...args) {
            const result = created?.apply(this, args);
            const chooser = this.widgets?.find((w) => w.name === "preset");
            if (!chooser) return result;
            let applying = false;
            const presetCallback = chooser.callback;
            chooser.callback = (value, ...rest) => {
                if (presets[value]) {
                    applying = true;
                    try {
                        for (const [name, setting] of Object.entries(presets[value])) {
                            const widget = this.widgets.find((w) => w.name === name);
                            if (widget) {
                                widget.value = setting;
                                widget.callback?.(setting);
                            }
                        }
                    } finally {
                        applying = false;
                    }
                    app.graph?.setDirtyCanvas(true, true);
                }
                return presetCallback?.call(chooser, value, ...rest);
            };
            const controlled = new Set(Object.values(presets).flatMap((p) => Object.keys(p)));
            for (const widget of this.widgets) {
                if (!controlled.has(widget.name)) continue;
                const callback = widget.callback;
                widget.callback = function (...values) {
                    if (!applying) chooser.value = "Custom";
                    return callback?.apply(this, values);
                };
            }
            chooser.value = "Custom";
            installSavedPresets(this, chooser);
            installAutoPreset(this);
            installStageControls(this);
            installLayout(this);
            return result;
        };
    },
});

const STORAGE_KEY = "H3Progressive.savedPresets.v1";

function readSaved() {
    const values = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");
    if (!values || Array.isArray(values) || typeof values !== "object") throw new Error("Invalid preset library");
    return values;
}

function installSavedPresets(node, chooser) {
    const fields = node.widgets.filter((w) => w.name !== "preset" && !w.name.startsWith("auto_") &&
        ["string", "number", "boolean"].includes(typeof w.value));
    const names = () => ["Select saved preset", ...Object.keys(readSaved())];
    const saved = node.addWidget("combo", "saved_preset", "Select saved preset", (name) => {
        const values = readSaved()[name];
        if (!values) return;
        for (const widget of fields) {
            if (!Object.hasOwn(values, widget.name)) continue;
            const value = values[widget.name];
            if (typeof value !== typeof widget.value) continue;
            const options = widget.options?.values;
            if (Array.isArray(options) && !options.includes(value)) continue;
            widget.value = value;
            widget.callback?.(value);
        }
        chooser.value = "Custom";
        app.graph?.setDirtyCanvas(true, true);
    }, { values: names });
    saved.options.serialize = false;
    function button(label, action) {
        const widget = node.addWidget("button", label, null, async () => {
            try { await action(); } catch (error) { alert(`H3 presets: ${error.message}`); }
        });
        widget.options ??= {};
        widget.options.serialize = false;
        return widget;
    }
    button("Save preset", () => {
        const name = prompt("Preset name", saved.value === "Select saved preset" ? "My preset" : saved.value)?.trim();
        if (!name) return;
        if (name.length > 100 || ["__proto__", "constructor", "prototype", "Select saved preset"].includes(name)) throw new Error("Invalid preset name");
        const library = readSaved();
        if (Object.hasOwn(library, name) && !confirm(`Overwrite preset '${name}'?`)) return;
        const values = Object.fromEntries(fields.map((w) => [w.name, w.value]));
        library[name] = values;
        localStorage.setItem(STORAGE_KEY, JSON.stringify(library));
        saved.value = name;
    });
    button("Export presets JSON", () => {
        const url = URL.createObjectURL(new Blob([JSON.stringify(readSaved(), null, 2)], { type: "application/json" }));
        const link = document.createElement("a");
        link.href = url;
        link.download = "h3-progressive-presets.json";
        link.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
    });
    button("Import presets JSON", () => {
        const input = document.createElement("input");
        input.type = "file";
        input.accept = ".json,application/json";
        input.onchange = async () => {
            try {
                const file = input.files[0];
                if (!file) return;
                if (file.size > 1024 * 1024) throw new Error("Preset file must be under 1 MB");
                const incoming = JSON.parse(await file.text());
                if (!incoming || Array.isArray(incoming) || typeof incoming !== "object") throw new Error("Invalid preset file");
                const library = readSaved();
                const allowed = new Set(fields.map((w) => w.name));
                for (const [name, values] of Object.entries(incoming)) {
                    if (!name.trim() || name.length > 100 || ["__proto__", "constructor", "prototype", "Select saved preset"].includes(name) || !values || Array.isArray(values) || typeof values !== "object") throw new Error("Invalid preset entry");
                    if (Object.hasOwn(library, name) && !confirm(`Overwrite preset '${name}'?`)) continue;
                    library[name] = Object.fromEntries(Object.entries(values).filter(([key, value]) => allowed.has(key) && ["number", "string", "boolean"].includes(typeof value)));
                }
                localStorage.setItem(STORAGE_KEY, JSON.stringify(library));
                app.graph?.setDirtyCanvas(true, true);
            } catch (error) { alert(`H3 presets: ${error.message}`); }
        };
        input.click();
    });
    const rename = button("Rename preset", () => {
        const oldName = saved.value;
        const library = readSaved();
        if (!Object.hasOwn(library, oldName)) throw new Error("Choose a saved preset first. Built-in presets cannot be renamed.");
        const name = prompt("New preset name", oldName)?.trim();
        if (!name || name === oldName) return;
        if (name.length > 100 || ["__proto__", "constructor", "prototype", "Select saved preset"].includes(name)) throw new Error("Invalid preset name");
        if (Object.hasOwn(library, name)) throw new Error("A preset with that name already exists. Choose another name.");
        const renamed = Object.fromEntries(Object.entries(library).map(([key, values]) => [key === oldName ? name : key, values]));
        localStorage.setItem(STORAGE_KEY, JSON.stringify(renamed));
        const nodes = new Set([node, ...(app.graph?._nodes || []).filter((n) => n.type === "H3ProgressiveTiledSampler")]);
        for (const target of nodes) {
            for (const key of ["auto_preset_before", "auto_preset_after"]) {
                const route = target.widgets?.find((w) => w.name === key);
                if (route?.value === `Saved: ${oldName}`) route.value = `Saved: ${name}`;
            }
            const data = target.widgets?.find((w) => w.name === "auto_preset_data");
            if (data) {
                const snapshot = JSON.parse(data.value || "{}");
                if (Object.hasOwn(snapshot,oldName)) { snapshot[name]=snapshot[oldName];delete snapshot[oldName];data.value=JSON.stringify(snapshot); }
            }
            const selector = target.widgets?.find((w) => w.name === "saved_preset");
            if (selector?.value === oldName) selector.value = name;
            const quick = target.widgets?.find((w) => w.name === "Preset");
            if (quick?.value === `Saved: ${oldName}`) quick.value = `Saved: ${name}`;
        }
        app.graph?.setDirtyCanvas(true, true);
    });
    rename.serialize = false;

    const remove = button("Delete preset", () => {
        const name = saved.value;
        const library = readSaved();
        if (!Object.hasOwn(library, name)) throw new Error("Choose a saved preset first. Built-in presets cannot be deleted.");
        if (!confirm(`Delete preset '${name}'? Current sampler settings will be kept.`)) return;
        delete library[name];
        localStorage.setItem(STORAGE_KEY, JSON.stringify(library));
        const nodes = new Set([node, ...(app.graph?._nodes || []).filter((n) => n.type === "H3ProgressiveTiledSampler")]);
        for (const target of nodes) {
            for (const key of ["auto_preset_before", "auto_preset_after"]) {
                const route = target.widgets?.find((w) => w.name === key);
                if (route?.value === `Saved: ${name}`) route.value = "Custom";
            }
            const data = target.widgets?.find((w) => w.name === "auto_preset_data");
            if (data) { const snapshot=JSON.parse(data.value || "{}");delete snapshot[name];data.value=JSON.stringify(snapshot); }
            const selector = target.widgets?.find((w) => w.name === "saved_preset");
            const quick = target.widgets?.find((w) => w.name === "Preset");
            if (selector?.value === name || quick?.value === `Saved: ${name}`) {
                if (selector) selector.value = "Select saved preset";
                const preset = target.widgets?.find((w) => w.name === "preset");
                if (preset) preset.value = "Custom";
                if (quick) quick.value = "Custom";
            }
        }
        app.graph?.setDirtyCanvas(true, true);
    });
    remove.serialize = false;

}


function installAutoPreset(node) {
    const get = (name) => node.widgets.find((w) => w.name === name);
    const data = get("auto_preset_data");
    if (!data) return;
    const routes = [get("auto_preset_before"), get("auto_preset_after")];
    const allowed = new Set(node.widgets.filter((w) => !["preset","saved_preset"].includes(w.name) && !w.name.startsWith("auto_") && !w.name.includes("stage3") && ["string","number","boolean"].includes(typeof w.value)).map((w) => w.name));
    function snapshot() {
        let previous = {};
        try { previous = JSON.parse(data.value || "{}"); } catch { /* fresh snapshot */ }
        const library = readSaved();
        const values = {};
        for (const route of routes) {
            if (route.value === "Saved: 1080p Superfast +Tile") route.value = "Saved: 1080p Superfast + Tile";
            if (!route.value.startsWith("Saved: ")) continue;
            const name = route.value.slice(7);
            const source = Object.hasOwn(library,name) ? library[name] : previous?.[name];
            if (source && typeof source === "object") values[name] = Object.fromEntries(Object.entries(source).filter(([key]) => allowed.has(key)));
        }
        data.value = JSON.stringify(values);
        return data.value;
    }
    for (const route of routes) {
        route.type = "combo";
        route.options ??= {};
        route.options.values = () => [...new Set(["Custom", ...Object.keys(readSaved()).map((name) => `Saved: ${name}`), ...(Object.hasOwn(presets,route.value) ? [] : [route.value])])];
        const callback = route.callback;
        route.callback = function (...args) { const result=callback?.apply(this,args);snapshot();return result; };
    }
    data.serializeValue = snapshot;
    data.beforeQueued = snapshot;
    const configured = node.onConfigure;
    node.properties ??= {};
    node.properties.h3_auto_preset_version = 2;
    node.properties.h3_temporal_version = 1;
    node.onConfigure = function (info, ...args) {
        const result = configured?.call(this,info,...args);
        if (!info?.properties?.h3_temporal_version) {
            for (const stage of ["stage1", "stage2", "refine"]) {
                for (const [field, value] of Object.entries({segmented:false,segment_seconds:5,context_frames:24})) {
                    get(`${stage}_${field}`).value = value;
                }
            }
        }
        if (!info?.properties?.h3_auto_preset_version) {
            const firstAuto = node.widgets.findIndex((w) => w.name === "auto_preset_enabled");
            const oldSaved = info?.widgets_values?.[firstAuto];
            if (typeof oldSaved === "string") get("saved_preset").value = oldSaved;
            for (const [key,value] of Object.entries({auto_preset_enabled:true,auto_preset_seconds:5,auto_preset_before:"Saved: 1080p Superfast",auto_preset_after:"Saved: 1080p Superfast + Tile",auto_shot_seconds:5,auto_preset_data:"{}"})) get(key).value=value;
        }
        if ((info?.properties?.h3_auto_preset_version || 0) < 2 && get("auto_shot_seconds").value === 0) get("auto_shot_seconds").value = 5;
        // Keep old workflows' parameter values; retire the built-in selectors.
        get("preset").value = "Custom";
        for (const route of routes) {
            if (route.value === "Saved: 1080p Superfast +Tile") route.value = "Saved: 1080p Superfast + Tile";
            if (Object.hasOwn(presets,route.value)) route.value = "Custom";
        }
        node.properties ??= {};
        node.properties.h3_auto_preset_version = 2;
        node.properties.h3_temporal_version = 1;
        return result;
    };
}

