"""Execute a named, configuration-defined research stage without a shell."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--execute", action="store_true", help="Run the command; default only prints it")
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    root = (config_path.parent/config["project_root"]).resolve()
    if args.stage not in config["stages"]:
        parser.error("Choose a configured stage: "+", ".join(config["stages"]))
    command = [sys.executable]+config["stages"][args.stage]
    print(json.dumps({"stage": args.stage, "cwd": str(root), "command": command}, indent=2), flush=True)
    if args.execute:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(root/"src")+(os.pathsep+env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        subprocess.run(command, cwd=root, env=env, check=True)


if __name__ == "__main__":
    main()
