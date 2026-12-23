"""Shared Cell framing, networkless interpreter and bounded JSON transport."""
import io
import json
import os
from pathlib import Path
import select
import subprocess
from time import perf_counter


def cell_source(text):
    """Honor an explicit top-level delimiter. Never guess or retry broken code."""
    import tokenize
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.COMMENT and tok.start[1]==0 and tok.string.rstrip()=='# END_CELL':
                return ''.join(text.splitlines(keepends=True)[:tok.start[0]])
    except (tokenize.TokenError, IndentationError):
        pass
    return text


def worker(program):
    image = (Path(os.environ['R5_REFERENCE'])/'hexa/worker-image-id.txt').read_text().strip()
    command = ['docker', 'run', '-i', '--rm', '--network=none', '--pull=never', '--read-only',
               '--cap-drop=ALL', '--security-opt=no-new-privileges', '--user=65534:65534',
               '--pids-limit=24', '--memory=1g', '--cpus=1', '-e', 'OPENBLAS_NUM_THREADS=1']
    return subprocess.Popen(command + [image, 'python', '-IBu', '-c', program],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)


def send(stream, value):
    raw = memoryview((json.dumps(value, allow_nan=False)+'\n').encode())
    while raw:
        raw = raw[stream.write(raw):]


def receive(stream, deadline, limit):
    buf = bytearray()
    while len(buf) <= limit:
        remaining = deadline - perf_counter()
        if remaining <= 0 or not select.select([stream], [], [], remaining)[0]:
            raise TimeoutError('Policy deadline')
        block = os.read(stream.fileno(), 65536)
        if not block:
            raise EOFError('Disconnected')
        buf.extend(block)
        if len(buf) > limit:
            raise ValueError('Message too large')
        if buf.endswith(b'\n'):
            return json.loads(buf)
    raise ValueError('Message too large')
