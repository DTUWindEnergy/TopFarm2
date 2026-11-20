"""Open the TopFarm GUI in your browser: python -m topfarm.project.gui [--port 5006] [--no-browser]

The page is served on this computer only (localhost), and only pages from that address may
connect to it. --shortcut puts a TopFarm icon on the Desktop that does the same (Windows).
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path


def powershell_text(value):
    return "'" + re.sub("(['‘’‚‛])", r"\1\1", str(value)) + "'"  # PowerShell's curly quotes too


def make_shortcut():
    """A Desktop shortcut that starts the GUI with this Python, so no environment needs activating."""
    if sys.platform != "win32":
        print(f"Shortcuts are made on Windows only. Start the GUI with: {sys.executable} -m topfarm.project.gui")
        return 0
    script = ("$link = Join-Path ([Environment]::GetFolderPath('Desktop')) 'TopFarm.lnk'; "  # also a OneDrive Desktop
              "$s = (New-Object -ComObject WScript.Shell).CreateShortcut($link); "
              f"$s.TargetPath = {powershell_text(sys.executable)}; $s.Arguments = '-m topfarm.project.gui'; "
              f"$s.IconLocation = {powershell_text(Path(__file__).with_name('TopFarm.ico'))}; "
              f"$s.WorkingDirectory = {powershell_text(Path.home())}; $s.Description = 'TopFarm GUI'; $s.Save(); $link")
    done = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True, check=True)
    print(f"Made {done.stdout.strip()}: double-click it to open the TopFarm GUI.")
    return 0


def run_gui(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=5006, help="Port to serve the page on (default 5006).")
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser.")
    parser.add_argument("--shortcut", action="store_true", help="Put a TopFarm icon on the Desktop (Windows).")
    args = parser.parse_args(argv)
    if args.shortcut:
        return make_shortcut()
    try:
        import panel as pn
    except ImportError:
        raise SystemExit('The GUI needs Panel: pip install "panel>=1.8" (or pip install topfarm[gui]).')
    from .app import build_app

    pn.extension("tabulator")
    print(f"TopFarm GUI at http://localhost:{args.port} (press Ctrl+C to stop)")
    if sys.platform == "win32":
        print("Tip: python -m topfarm.project.gui --shortcut puts a TopFarm icon on your Desktop.")
    pn.serve(build_app, port=args.port, address="localhost", show=not args.no_browser, title="TopFarm",
             websocket_origin=[f"localhost:{args.port}", f"127.0.0.1:{args.port}"])
    return 0


if __name__ == "__main__":
    raise SystemExit(run_gui())
