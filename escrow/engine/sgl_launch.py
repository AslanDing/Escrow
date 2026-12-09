"""SGLang's server started with an API key that is on no command line.

    ESCROW_SGL_API_KEY_FILE=/path/to/key python -m escrow.engine.sgl_launch --model-path M --port P ...

``python -m sglang.launch_server --api-key K`` leaves K in /proc/<pid>/cmdline, which every user
of the host can read. SGLang 0.5.23 takes the key
from its arguments only: there is no environment variable for it. This launcher does what the
``__main__`` of sglang/launch_server.py does (load_plugins, prepare_server_args, run_server,
kill_process_tree), with ``--api-key <the key>`` added to the argument list inside the process;
the command line the kernel shows is the one the process was started with. SGLang starts its
other processes with multiprocessing's "spawn" and hands them the arguments through a pipe, so
their command lines do not hold the key either. It needs nothing but SGLang and the standard library, and works for a server with
escrow's plugin and for a stock one.

The key file: a regular file (not a link), owned by the user the server runs as, with no
permission bit for the group or for others; its first line is the key. The clients
(escrow.engine.sgl, escrow.engine.plain) take the key with ``api_key()``: from the same file
(ESCROW_SGL_API_KEY_FILE), else from ESCROW_SGL_API_KEY.

Two things SGLang itself decides and this does not change:
  - /health*, /ready* and /metrics answer without the key (sglang/srt/utils/auth.py: for probes);
    every other endpoint, /generate first of all, needs it;
  - at --log-level info SGLang logs its resolved arguments, the key among them. The key is taken
    out of every log record this process makes (``_redact``); the run scripts also keep
    --log-level warning.
"""

import logging
import os
import stat
import sys

ENV_FILE = "ESCROW_SGL_API_KEY_FILE"
ENV_KEY = "ESCROW_SGL_API_KEY"
_cache: dict = {}  # (file, value of the variable) -> the key: read once


def read_key_file(path: str) -> str:
    """The key in ``path``; refused unless the file is a regular file of this user's that
    nobody else can read."""
    st = os.lstat(path)
    if not stat.S_ISREG(st.st_mode):
        raise PermissionError(f"{ENV_FILE}: {path} is not a regular file")
    if st.st_uid != os.getuid():
        raise PermissionError(f"{ENV_FILE}: {path} is not owned by uid {os.getuid()}")
    if st.st_mode & 0o077:
        raise PermissionError(f"{ENV_FILE}: {path} has permission bits for group or others "
                              f"({stat.S_IMODE(st.st_mode):04o}); chmod 600")
    with open(path, encoding="ascii") as f:
        key = f.readline().strip()
    if not key:
        raise ValueError(f"{ENV_FILE}: {path} is empty")
    return key


def api_key() -> str | None:
    """A client's key for the engine: the file named by ESCROW_SGL_API_KEY_FILE if set (it wins),
    else ESCROW_SGL_API_KEY, else None (a server without a key). Read once."""
    k = (os.environ.get(ENV_FILE), os.environ.get(ENV_KEY))
    if k not in _cache:
        _cache[k] = read_key_file(k[0]) if k[0] else (k[1] or None)
    return _cache[k]


def _redact(key: str) -> None:
    """The key out of this process's log records, whatever handlers SGLang sets up later."""
    old = logging.getLogRecordFactory()

    def factory(*a, **kw):
        r = old(*a, **kw)
        try:
            if isinstance(r.msg, str) and key in r.msg:
                r.msg = r.msg.replace(key, "<api key>")
            if isinstance(r.args, tuple):
                r.args = tuple(x.replace(key, "<api key>") if isinstance(x, str) and key in x
                               else x for x in r.args)
        except Exception:  # noqa: BLE001  (a log record is never worth a crash)
            pass
        return r
    logging.setLogRecordFactory(factory)


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if any(a == "--api-key" or a.startswith("--api-key=") for a in argv):
        raise SystemExit("sgl_launch: --api-key on the command line is what this launcher is "
                         f"for avoiding; put the key in a file and name it in {ENV_FILE}")
    path = os.environ.get(ENV_FILE)
    if not path:
        raise SystemExit(f"sgl_launch: set {ENV_FILE} to the key's file")
    try:
        key = read_key_file(path)
    except (OSError, ValueError) as e:
        raise SystemExit(f"sgl_launch: {e}") from None
    import sglang.launch_server as launcher  # (its __main__ block does not run on import)
    _redact(key)
    launcher.load_plugins()
    server_args = launcher.prepare_server_args([*argv, "--api-key", key])
    try:
        launcher.run_server(server_args)
    finally:
        launcher.kill_process_tree(os.getpid(), include_parent=False)


if __name__ == "__main__":
    main()
