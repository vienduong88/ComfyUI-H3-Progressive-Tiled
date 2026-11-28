"""Extract saved RefMod descriptions for existing H3 workflows."""


class H3RefModDescriptionExtractor:
    CATEGORY = "conditioning/video_models"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "extract"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "enabled": ("BOOLEAN", {"default": True}),
                "description": ("BOOLEAN", {"default": True}),
                "appearance": ("BOOLEAN", {"default": False}),
                "retained_details": ("BOOLEAN", {"default": False}),
                "voice": ("BOOLEAN", {"default": False}),
            },
            "optional": {"mods": ("H3_REF_MODS",)},
        }

    def extract(self, enabled=True, description=True, appearance=False,
                retained_details=False, voice=False, mods=None):
        if not enabled or not mods:
            return ("",)

        fields = [
            ("description", "Description", description),
            ("appearance", "Appearance", appearance),
            ("retained_attributes", "Retained details", retained_details),
            ("voice_description", "Voice", voice),
        ]
        subjects = {}
        for mod, strength in mods:
            if strength <= 0:
                continue
            name = str(getattr(mod, "subject_name", "") or mod.name).strip()
            sections = subjects.setdefault(name, {})
            for attribute, label, selected in fields:
                if not selected:
                    continue
                value = str(getattr(mod, attribute, "") or "").strip()
                if value:
                    values = sections.setdefault(label, [])
                    if value not in values:
                        values.append(value)

        paragraphs = []
        for name, sections in subjects.items():
            if sections:
                body = "\n\n".join(
                    label + ":\n" + "\n".join(values)
                    for label, values in sections.items()
                )
                paragraphs.append(name + ":\n" + body)
        return ("\n\n".join(paragraphs),)


NODE_CLASS_MAPPINGS = {"H3RefModDescriptionExtractor": H3RefModDescriptionExtractor}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3RefModDescriptionExtractor": "H3 RefMod Description Extractor",
}
