import subprocess
import sys
from pathlib import Path


# Our own interpreter on code or a script the tests wrote, all three pipes held: the one place
# where the tests start a process.
def python(args: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> subprocess.Popen[bytes]:
    # Approved S603 (E4): our own interpreter and arguments the tests wrote, no outside input.
    return subprocess.Popen(  # noqa: S603
        [sys.executable, *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=cwd, env=env
    )
