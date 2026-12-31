import os
import sys

if os.environ.get("SUBHUE_JOB_ID"):
    sys.stderr.write(f"[subhue-async] started pid={os.getpid()} py={sys.executable}\n")
    sys.stderr.flush()

from subhue.cli.main import app

if __name__ == "__main__":
    app()
