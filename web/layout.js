let layoutId = 0;

// Keep native widgets as the serialized source of truth; the panel edits them.
export function installLayout(node) {
    const panelId = `h3-panel-${++layoutId}`;
    let quickPreset, quickAuto, quickSeconds;
    const source = [...node.widgets];
    const byName = new Map(source.filter((w) => !w.name.includes("stage3")).map((w) => [w.name, w]));
    const root = document.createElement("div");
    root.className = "h3-progressive-panel";
    root.innerHTML = `<style>
.h3-progressive-panel{box-sizing:border-box;height:auto;overflow:visible;padding:12px;background:#202328;color:#e5e7eb;font:12px system-ui;scrollbar-width:thin}
.h3-progressive-panel *{box-sizing:border-box}
.h3-progressive-panel .h3-stages{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}
.h3-progressive-panel .h3-common{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;margin-top:10px}
.h3-progressive-panel section{background:#2b2f35;border:1px solid #414751;border-radius:8px;padding:10px;min-width:0}
.h3-progressive-panel h3{margin:0 0 10px;font-size:14px;color:#c7dcff}
.h3-progressive-panel .h3-row{display:grid;grid-template-columns:minmax(70px,.85fr) minmax(0,1.15fr);gap:7px;align-items:center;margin:7px 0}
.h3-progressive-panel label{color:#c5cad3;overflow-wrap:anywhere}
.h3-progressive-panel input,.h3-progressive-panel select,.h3-progressive-panel button{width:100%;min-width:0;border:1px solid #505866;border-radius:4px;background:#191c21;color:#f2f4f8;padding:6px;font:12px system-ui}
.h3-progressive-panel input[type=checkbox]{width:17px;height:17px;justify-self:end;accent-color:#78aaff}
.h3-progressive-panel button{cursor:pointer;margin:4px 0;background:#38465d;text-align:center}
.h3-progressive-panel input:focus,.h3-progressive-panel select:focus{outline:1px solid #85b3ff}
.h3-progressive-panel .h3-note{font-size:11px;color:#9ca8bb;margin:8px 0 0;line-height:1.4}
.h3-progressive-panel .h3-heading{margin:16px 0 0;font-size:13px;color:#c7dcff}
</style>`;
    const stages = document.createElement("div"); stages.className = "h3-stages";root.append(stages);
    
    const common = document.createElement("div");common.className = "h3-common";root.append(common);
    const controls = [];
    const used = new Set();
    function section(parent, title, fields, note) {
        const card = document.createElement("section");
        const header = document.createElement("h3");header.textContent = title;card.append(header);parent.append(card);
        for (const [name, label] of fields) {
            const widget = byName.get(name);
            if (!widget) continue;
            used.add(name);
            const row = document.createElement("div");row.className = "h3-row";
            const caption = document.createElement("label");caption.textContent = label;row.append(caption);
            const isButton = widget.type === "button";
            const combo = widget.type === "combo" || widget.options?.values;
            const input = document.createElement(isButton ? "button" : combo ? "select" : "input");
            input.title = widget.options?.tooltip || name;
            if (isButton) {
                input.textContent = label;
                row.style.display = "block";caption.remove();
                input.onclick = () => { widget.callback?.call(widget, widget.value, appCanvas(), node); refresh(); };
            } else {
                if (!combo) {
                    input.type = typeof widget.value === "boolean" ? "checkbox" : typeof widget.value === "number" ? "number" : "text";
                    if (input.type === "number") {
                        if (widget.options?.min != null) input.min = widget.options.min;
                        if (widget.options?.max != null) input.max = widget.options.max;
                        input.step = Number.isInteger(widget.value) && !name.endsWith("_segment_seconds") && !name.endsWith("_strength") && !["tile_denoise","structure_lock","tile_overlap","auto_preset_seconds","auto_shot_seconds"].includes(name) ? "1" : "any";
                    }
                }
                input.onchange = () => {
                    let value = input.type === "checkbox" ? input.checked : input.type === "number" ? Number(input.value) : input.value;
                    if (input.type === "number") {
                        if (!Number.isFinite(value) || input.value === "") { refresh(); return; }
                        if (widget.options?.min != null) value = Math.max(widget.options.min, value);
                        if (widget.options?.max != null) value = Math.min(widget.options.max, value);
                        if (input.step === "1") value = Math.round(value);
                    }
                    widget.value = value;
                    widget.callback?.call(widget, value, appCanvas(), node);
                    node.graph?.setDirtyCanvas(true, true);
                    refresh();
                };
                if (combo) input.onfocus = () => syncOptions(widget, input);
            }
            caption.htmlFor = input.id = `${panelId}-${controls.length}`;
            row.append(input);card.append(row);
            controls.push({ widget, input, combo, isButton, row });
        }
        if (note) { const p = document.createElement("p");p.className = "h3-note";p.textContent = note;card.append(p); }
    }
    const segmentFields = (stage) => [[`${stage}_segmented`,"Split into segments"],[`${stage}_segment_seconds`,"Segment seconds"],[`${stage}_context_frames`,"Context frames"]];
    const segmentNote = "Context overlaps at 24 fps with a smooth blend; segment length includes context. OFF processes the whole shot.";
    section(stages,"Stage 1",[["stage1_width","Width"],["stage1_height","Height"],["stage1_steps","Steps"],["stage1_sampler","Sampler"],["stage1_scheduler","Scheduler"],...segmentFields("stage1")],segmentNote + " Each segment receives the full prompt and may repeat actions; keep OFF for ordered narratives.");
    section(stages,"Stage 2",[["enable_stage2","Enabled"],["stage2_tiled","Tile enabled"],["stage2_tile_width","Tile width"],["stage2_tile_height","Tile height"],["stage2_width","Width"],["stage2_height","Height"],["stage2_steps","Steps"],["stage2_sampler","Sampler"],["stage2_scheduler","Scheduler"],...segmentFields("stage2")],"OFF skips this stage. Tile OFF samples the whole frame. " + segmentNote);
    section(stages,"Stage 3 / Refine",[["enable_refine","Enabled"],["refine_tiled","Tile enabled"],["tile_mode","Mode"],["target_width","Target width"],["target_height","Target height"],["tile_width","Tile width"],["tile_height","Tile height"],["tile_refine_steps","Steps"],["refine_sampler","Sampler"],["refine_scheduler","Scheduler"],["tile_denoise","Denoise"],["tile_overlap","Overlap"],["structure_lock","Structure lock"],["tile_coordinates","Coordinates"],...segmentFields("refine"),["refine_sharp_enabled","LMS Sharp enabled"],["refine_sharp_lora","LMS Sharp file"],["refine_sharp_strength","LMS Sharp weight"],["refine_ic_enabled","IC LoRA enabled"],["refine_ic_lora","IC LoRA file"],["refine_ic_strength","IC LoRA weight"]],"OFF returns the last enabled stage at its own size. Tile OFF refines the whole frame. model_upscale only upscales. LMS Sharp then IC apply only during Refine. " + segmentNote);
    section(common,"Presets",[["saved_preset","Preset"],["Save preset","Save preset"],["Rename preset","Rename preset"],["Delete preset","Delete preset"],["Export presets JSON","Export JSON"],["Import presets JSON","Import JSON"]],"Manual preset is used when Auto preset is OFF.");
    section(common,"Auto preset",[["auto_preset_enabled","Enabled"],["auto_preset_seconds","Tile starts after (s)"],["auto_preset_before","Before / equal"],["auto_preset_after","After"],["auto_shot_seconds","Shot seconds (0=latent)"]],"Before: duration <= threshold. After: duration > threshold. 0 shot seconds reads actual aligned H3 latent duration; connect shot seconds to use the requested duration.");
    section(common,"Sampling & upscale",[["step_mode","Step mode"],["stage_scheduler","Shared scheduler"],["stage1_end","Stage 1 end"],["stage2_end","Stage 2 end"],["upscale_model_name","Upscale model"]],"Per-stage mode uses Steps above. input_sigmas uses the connected SIGMAS and stage boundaries.");
    section(common,"Global reference",[["global_context","Enabled"],["global_reference_width","Max width"],["global_reference_height","Max height"]],"Shared reference comes from the last enabled generation stage.");
    section(common,"Preview",[["preview_enabled","Enabled"],["preview_mode","Mode"],["preview_max_size","Max size"],["preview_every","Every N steps"],["preview_frame","Frame"],["preview_device","Device"]]);
    const remaining = source.filter((w) => !used.has(w.name) && !w.name.includes("stage3") && !["auto_preset_data","preset"].includes(w.name));
    if (remaining.length) section(common,"Other settings",remaining.map((w) => [w.name,w.name]));
    function appCanvas() { return node.graph?.list_of_graphcanvas?.[0]; }
    function syncOptions(widget,input) {
        let values = widget.options?.values;
        if (typeof values === "function") values = values.call(widget);
        if (!Array.isArray(values)) return;
        const options = values.map((v) => typeof v === "object" ? v.content ?? v.value : v);
        if (input.dataset.options !== JSON.stringify(options)) {
            input.replaceChildren(...options.map((value) => { const option=document.createElement("option");option.value=String(value);option.textContent=value === "Select saved preset" ? "Custom" : String(value);return option; }));
            input.dataset.options=JSON.stringify(options);
        }
    }
    function refresh() {
        if (quickPreset) quickPreset.value = currentPreset();
        if (quickAuto) quickAuto.value = byName.get("auto_preset_enabled").value;
        if (quickSeconds) quickSeconds.value = byName.get("auto_shot_seconds").value;
        for (const {widget,input,combo,isButton,row} of controls) {
            const connected = node.inputs?.some((i) => i.widget?.name === widget.name && i.link != null);
            row.style.opacity = connected ? ".5" : "1";
            input.disabled = !!connected;
            if (isButton || document.activeElement === input) continue;
            if (combo) syncOptions(widget,input);
            if (input.type === "checkbox") input.checked = !!widget.value;
            else if (input.value !== String(widget.value)) input.value = String(widget.value);
        }
    }
    root.addEventListener("pointerdown", (event) => event.stopPropagation());
    root.addEventListener("wheel", (event) => event.stopPropagation());
    for (const widget of source) {
        widget.hidden = true;
        widget.computeSize = () => [0,-4];
        widget.draw = () => {};
    }
    const dialog = document.createElement("dialog");
    dialog.className = "h3-progressive-dialog";
    dialog.style.cssText = "position:fixed;left:50%;top:50%;margin:0;width:1120px;max-width:none;max-height:none;overflow:hidden;padding:0;border:1px solid #596577;border-radius:10px;background:#202328;color:#e5e7eb;transform:translate(-50%,-50%) scale(var(--h3-fit,1));transform-origin:center;box-shadow:0 20px 90px #0009";
    const style = document.createElement("style");
    style.textContent = `.h3-progressive-dialog::backdrop{background:#0009}
.h3-progressive-dialog .h3-modal-header{display:flex;align-items:center;gap:10px;padding:12px 16px;border-bottom:1px solid #414751;font:14px system-ui}
.h3-progressive-dialog .h3-modal-header strong{flex:1}
.h3-progressive-dialog button.h3-tab,.h3-progressive-dialog button.h3-close{padding:7px 16px;border:1px solid #505866;background:#2b2f35;border-radius:5px;color:#e5e7eb;cursor:pointer;font:13px system-ui}
.h3-progressive-dialog button.h3-tab[aria-selected=true]{background:#42628c;border-color:#8ab6ee}
.h3-progressive-dialog [hidden]{display:none!important}
.h3-progressive-dialog .h3-common{margin-top:0}
.h3-progressive-dialog .h3-footer{padding:8px 16px 12px;color:#a9b4c5;font:11px system-ui}`;
    const header = document.createElement("div");header.className = "h3-modal-header";
    const title = document.createElement("strong");title.textContent = "H3 Progressive Tiled Sampler";header.append(title);
    const tabs = document.createElement("div");tabs.setAttribute("role","tablist");header.append(tabs);
    stages.id = `${panelId}-stages`;stages.setAttribute("role","tabpanel");
    common.id = `${panelId}-settings`;common.setAttribute("role","tabpanel");
    const tabButtons = [];
    function fit() {
        if (!dialog.open) return;
        const scale = Math.min(1, (window.innerWidth-32)/dialog.scrollWidth, (window.innerHeight-32)/dialog.scrollHeight);
        dialog.style.setProperty("--h3-fit", String(Math.max(.01, scale)));
    }
    function selectTab(index) {
        stages.hidden = index !== 0;
        common.hidden = index !== 1;
        tabButtons.forEach((button,i) => {button.setAttribute("aria-selected",String(i===index));button.tabIndex=i===index?0:-1;});
        refresh();fit();
    }
    for (const [index,label] of ["Stages", "Settings"].entries()) {
        const button = document.createElement("button");button.className = "h3-tab";button.textContent = label;
        button.setAttribute("role","tab");button.id = `${panelId}-tab-${index}`;
        button.setAttribute("aria-controls",index===0?stages.id:common.id);
        (index===0?stages:common).setAttribute("aria-labelledby",button.id);
        button.onclick = () => selectTab(index);
        button.onkeydown = (event) => {
            if (["ArrowLeft","ArrowRight","Home","End"].includes(event.key)) {
                event.preventDefault();const target=event.key==="Home"?0:event.key==="End"?1:1-index;
                selectTab(target);tabButtons[target].focus();
            }
        };
        tabButtons.push(button);tabs.append(button);
    }
    const close = document.createElement("button");close.className = "h3-close";close.textContent = "Done / Close";
    close.onclick = () => { document.activeElement?.blur();dialog.close(); };header.append(close);
    const footer = document.createElement("div");footer.className = "h3-footer";
    footer.textContent = "Changes apply immediately. Close this window to return to the sampler. Preview stays on the node.";
    dialog.append(style,header,root,footer);
    dialog.addEventListener("cancel",() => document.activeElement?.blur());
    dialog.addEventListener("close",() => {
        window.removeEventListener("resize",fit);
        dialog.remove();node.graph?.setDirtyCanvas(true,true);
    });
    const settingsButton = node.addWidget("button","Settings",null,() => {
        refresh();
        if (!dialog.isConnected) document.body.append(dialog);
        if (!dialog.open) dialog.showModal();
        selectTab(0);fit();
        window.addEventListener("resize",fit);
    });
    settingsButton.serialize = false;
    settingsButton.options ??= {};
    settingsButton.options.serialize = false;
    const preset = byName.get("preset");
    const savedPreset = byName.get("saved_preset");
    const savedPlaceholder = "Select saved preset";
    let applyingPreset = false;
    function currentPreset() {
        return savedPreset.value !== savedPlaceholder ? `Saved: ${savedPreset.value}` : "Custom";
    }
    function presetOptions(widget) {
        const values = widget.options?.values;
        return typeof values === "function" ? values.call(widget) : values || [];
    }
    for (const widget of source) {
        const callback = widget.callback;
        if (widget === preset || widget === savedPreset) {
            widget.callback = function (...args) {
                applyingPreset = true;
                try { return callback?.apply(this,args); }
                finally {
                    applyingPreset = false;
                    if (widget === preset) savedPreset.value = savedPlaceholder;
                    refresh();
                }
            };
        } else if (widget.type !== "button" && !widget.name.startsWith("auto_")) {
            widget.callback = function (...args) {
                if (!applyingPreset) {
                    preset.value = "Custom";
                    savedPreset.value = savedPlaceholder;
                }
                const result = callback?.apply(this,args);
                if (!applyingPreset) refresh();
                return result;
            };
        }
    }
    quickPreset = node.addWidget("combo","Preset",currentPreset(),(value) => {
        if (value.startsWith("Saved: ")) {
            savedPreset.value = value.slice(7);
            savedPreset.callback?.call(savedPreset,savedPreset.value);
        } else {
            preset.value = value;
            preset.callback?.call(preset,value);
        }
        refresh();node.graph?.setDirtyCanvas(true,true);
    }, { values: () => ["Custom", ...presetOptions(savedPreset).filter((name) => name !== savedPlaceholder).map((name) => `Saved: ${name}`)] });
    quickPreset.serialize = false;
    quickPreset.options ??= {};
    quickPreset.options.serialize = false;
    quickPreset.options.tooltip = "Manual selection; used when Auto preset is OFF.";
    const autoEnabled = byName.get("auto_preset_enabled");
    if (autoEnabled) {
        quickAuto = node.addWidget("toggle","Auto preset",autoEnabled.value,(value) => {
            autoEnabled.value = value;autoEnabled.callback?.call(autoEnabled,value);
            refresh();node.graph?.setDirtyCanvas(true,true);
        });
        quickAuto.serialize = false;
        quickAuto.options ??= {};
        quickAuto.options.serialize = false;
    }
    const shotSeconds = byName.get("auto_shot_seconds");
    if (shotSeconds) {
        quickSeconds = node.addWidget("number","Shot seconds",shotSeconds.value,(value) => {
            if (!node.inputs?.some((i) => i.widget?.name === "auto_shot_seconds" && i.link != null) && Number.isFinite(value)) {
                shotSeconds.value = Math.min(3600,Math.max(0,value));
                shotSeconds.callback?.call(shotSeconds,shotSeconds.value);
            }
            refresh();node.graph?.setDirtyCanvas(true,true);
        }, { ...shotSeconds.options, min:0, max:3600, precision:2 });
        quickSeconds.serialize = false;
        quickSeconds.options.serialize = false;
        quickSeconds.options.tooltip = "Shot duration for Auto preset. Default 5 seconds; 0 reads the aligned latent duration.";
    }
    const draw = node.onDrawForeground;
    node.onDrawForeground = function (...args) { quickPreset.value = currentPreset();if (quickAuto) quickAuto.value = autoEnabled.value;if (quickSeconds) quickSeconds.value = shotSeconds.value;if (dialog.open) refresh();return draw?.apply(this,args); };
    const configure = node.onConfigure;
    function compact() {
        if (shotSeconds && !node.inputs?.some((i) => i.name === "auto_shot_seconds" || i.widget?.name === "auto_shot_seconds")) {
            const input = node.addInput("auto_shot_seconds","FLOAT",{widget:{name:"auto_shot_seconds"}});
            input.label = "Shot seconds";
        }
        const height = node.computeSize()[1];
        node.setSize([360,Math.max(180,height)]);
    }
    node.onConfigure = function (...args) { const result=configure?.apply(this,args);refresh();compact();return result; };
    const removed = node.onRemoved;
    node.onRemoved = function (...args) {
        if (dialog.open) dialog.close();
        window.removeEventListener("resize",fit);dialog.remove();return removed?.apply(this,args);
    };
    compact();selectTab(0);
    return root;
}
