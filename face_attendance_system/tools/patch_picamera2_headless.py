from pathlib import Path
import sysconfig


PREVIEWS_INIT = (
    Path(sysconfig.get_paths()["purelib"])
    / "picamera2"
    / "previews"
    / "__init__.py"
)
ORIGINAL_IMPORT = "from .drm_preview import DrmPreview\n"
OPTIONAL_IMPORT = (
    "try:\n"
    "    from .drm_preview import DrmPreview\n"
    "except ImportError:\n"
    "    DrmPreview = None\n"
)


def main():
    content = PREVIEWS_INIT.read_text()

    if OPTIONAL_IMPORT in content:
        print(f"Picamera2 headless patch already applied: {PREVIEWS_INIT}")
        return

    if ORIGINAL_IMPORT not in content:
        raise RuntimeError(f"Unexpected Picamera2 previews file: {PREVIEWS_INIT}")

    PREVIEWS_INIT.write_text(content.replace(ORIGINAL_IMPORT, OPTIONAL_IMPORT, 1))
    print(f"Applied Picamera2 headless patch: {PREVIEWS_INIT}")


if __name__ == "__main__":
    main()
