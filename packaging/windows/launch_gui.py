"""Windows GUI entry point for Strata DeepSeek V4.1 Flash (safe under pythonw.exe)."""
import ctypes
import os
from pathlib import Path
import sys
import traceback


def main():
    app_root = Path(__file__).resolve().parents[2]
    data_dir = Path(os.environ.get("STRATA_USER_DATA_DIR") or
                    (Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData/Local")) / "Strata-DeepSeek41"))
    os.environ["STRATA_PREBUILT"] = "1"
    os.environ.setdefault("STRATA_DEFAULT_VARIANT", "GSQ-RCO-IQ2_XS-1214-Uncensored")
    os.environ.setdefault("STRATA_DEFAULT_SOURCE", "huggingface")
    os.environ.setdefault("STRATA_USER_DATA_DIR", str(data_dir))
    os.environ["PYTHONUTF8"] = "1"
    bin_dir = str(app_root / "bin")
    os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")

    sys.path.insert(0, str(app_root))
    from tools.deepseek41 import launcher

    argv = sys.argv[1:] or ["gui"]
    raise SystemExit(launcher.main(argv))


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        data_dir = Path(os.environ.get("STRATA_USER_DATA_DIR") or
                        (Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData/Local")) / "Strata-DeepSeek41"))
        data_dir.mkdir(parents=True, exist_ok=True)
        log_file = data_dir / "gui-error.log"
        log_file.write_text(traceback.format_exc(), encoding="utf-8")
        if os.name == "nt":
            ctypes.windll.user32.MessageBoxW(
                0,
                f"Strata DeepSeek Manager failed to start.\n\nDetails were written to:\n{log_file}",
                "Strata DeepSeek V4.1 Flash",
                0x10,
            )
        raise
