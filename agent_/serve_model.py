"""Serve a mounted vision model with an already installed SGLang runtime."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
from urllib.request import ProxyHandler, Request, build_opener
import zlib

if __package__:
    from .model_setup import check_checkpoint, check_python, read_profile
    from .perception import image_content
else:
    from model_setup import check_checkpoint, check_python, read_profile
    from perception import image_content


HOST = '127.0.0.1'
# Run the installed console entry point with the explicitly selected Python.
# This also works for copied venvs whose console-script shebangs point elsewhere.
SGLANG_ENTRY = (
    'import sys; from importlib.metadata import distribution; '
    'sys.argv[0] = "sglang"; '
    'entry = next(ep for ep in distribution("sglang").entry_points '
    'if ep.group == "console_scripts" and ep.name == "sglang"); '
    'sys.exit(entry.load()())'
)


@dataclass(frozen=True)
class LaunchConfig:
    """Resolved model, interpreter, endpoint, cache, and server settings."""

    python: Path
    model_path: Path
    served_name: str
    port: int
    args: tuple[str, ...]
    environment: dict[str, str]
    work_dir: Path
    cache_dir: Path
    bundled_cuda: bool = False
    cuda_capability: str | None = None
    smoke_thinking: bool | None = None
    python_version: tuple[int, int] | None = None
    python_headers: bool = False

    @property
    def url(self) -> str:
        """Return the loopback base URL for the configured port."""
        return f'http://{HOST}:{self.port}'

    @property
    def command(self) -> list[str]:
        """Return the argument list that starts SGLang with this configuration.

        Use the selected Python and checkpoint, the local endpoint, CUDA, and
        the profile's extra arguments. This property does not start a process.
        """
        return [str(self.python), '-I', '-B', '-c', SGLANG_ENTRY, 'serve',
                '--model-path', str(self.model_path), '--served-model-name', self.served_name,
                '--host', HOST, '--port', str(self.port), '--device', 'cuda', *self.args]


def load_config(profile_path: Path | None, python: Path, model_override: Path | None,
                name_override: str | None, port: int, work_dir: Path,
                cache_dir: Path | None) -> LaunchConfig:
    """Resolve an optional profile and launch arguments into a `LaunchConfig`.

    `python` selects the existing interpreter. `model_override` and
    `name_override` replace profile values when supplied. `port` is for the
    loopback endpoint, `work_dir` is for logs, and `cache_dir` optionally moves
    caches out of the work directory. Validate paths, checkpoint metadata, and
    settings before returning. This function does not initialize CUDA.
    """
    profile = read_profile(profile_path) if profile_path else {}
    model = profile.get('model', {})
    runtime = profile.get('runtime', {})
    server = profile.get('server', {})
    backend = runtime.get('backend', 'sglang')
    if backend not in {'sglang', 'sglang-pennyroyal'}:
        raise ValueError(f'{backend!r} needs a separate launcher')
    model_path = model_override or model.get('path')
    if not model_path:
        raise ValueError('Provide --model or a --profile with model.path')
    model_path = Path(model_path).resolve()
    check_checkpoint(model_path, model)
    if not 1 <= port <= 65535:
        raise ValueError('Port must be between 1 and 65535')
    if not python.is_file():
        raise ValueError(f'Server Python does not exist: {python}')
    name = name_override or runtime.get('served_name') or model_path.name
    if not name or any(char.isspace() for char in name):
        raise ValueError('Served model name must be nonempty and contain no whitespace')

    args = list(server.get('args', ()))
    reserved = {'--host', '--port', '--model-path', '--model', '--served-model-name', '--device', '--config', '--'}
    for arg in args:
        if arg.split('=', 1)[0] in reserved:
            raise ValueError(f'{arg} conflicts with launcher-managed settings')
    template = model_path / 'chat_template.jinja'
    if template.is_file() and not any(arg.split('=', 1)[0] == '--chat-template' for arg in args):
        args.extend(('--chat-template', str(template)))
    env = server.get('env', {})
    if not all(re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*', key) and isinstance(value, str)
               for key, value in env.items()):
        raise ValueError('server.env must map environment variable names to strings')
    version = runtime.get('python')
    if version and not re.fullmatch(r'3\.\d+', version):
        raise ValueError('runtime.python must be a Python version such as 3.12')
    if runtime.get('headers') and not version:
        raise ValueError('runtime.headers requires runtime.python')
    work_dir = work_dir.resolve()
    return LaunchConfig(
        python.absolute(), model_path, name, port, tuple(args), env, work_dir,
        cache_dir.resolve() if cache_dir else work_dir / 'cache',
        server.get('bundled_cuda', False), server.get('cuda_capability'),
        server.get('smoke_thinking'), tuple(map(int, version.split('.'))) if version else None,
        runtime.get('headers', False),
    )


def python_probe(config: LaunchConfig, source: str, env: dict[str, str], deadline: float) -> str:
    """Run diagnostic Python `source` in the configured interpreter and `env`.

    `deadline` is an absolute monotonic time in seconds. Return stripped stdout
    on success. Raise an exception if the process fails or runs out of time.
    """
    timeout = min(45, deadline - time.monotonic())
    if timeout <= 0:
        raise TimeoutError('Server Python checks exceeded the startup deadline')
    result = subprocess.run([str(config.python), '-I', '-B', '-c', source], env=env,
                            timeout=timeout, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or f'Server Python probe exited with {result.returncode}')
    return result.stdout.strip()


def setup_bundled_cuda(config: LaunchConfig, env: dict[str, str], deadline: float) -> None:
    """Find the configured interpreter's CUDA toolkit and the host driver.

    Use `deadline` for interpreter discovery. Create linker aliases in the work
    directory and update the supplied `env` dict in place with compiler and
    library paths. Return `None` or raise if the toolkit or driver is missing.
    """
    site = python_probe(config, 'import sysconfig; print(sysconfig.get_path("purelib"))', env, deadline)
    cuda = Path(site) / 'nvidia/cu13'
    lib = cuda / 'lib'
    nvcc = cuda / 'bin/nvcc'
    if not nvcc.is_file() or not list(lib.glob('libcudart.so*')):
        raise RuntimeError(f'CUDA 13 toolkit is incomplete at {cuda}. Check the installed wheelhouse.')

    driver_dirs = ('/usr/local/nvidia/lib64', '/usr/local/nvidia/lib', '/usr/lib/x86_64-linux-gnu',
                   '/usr/lib64', *filter(None, env.get('LD_LIBRARY_PATH', '').split(os.pathsep)))
    driver = next((path.resolve() for directory in driver_dirs
                   for path in sorted(Path(directory).glob('libcuda.so*')) if path.is_file()), None)
    if not driver:
        raise RuntimeError('NVIDIA driver library was not found in the GPU session')

    # The server runtime and Kaggle inputs can be reused without modifying them.
    links = Path(tempfile.mkdtemp(prefix='cuda-linker-', dir=config.work_dir))
    for library in sorted(lib.glob('*.so.*')):
        alias = links / (library.name.split('.so.', 1)[0] + '.so')
        if alias.name != 'libcuda.so' and not alias.is_symlink():
            alias.symlink_to(library.resolve())
    (links / 'libcuda.so').symlink_to(driver)
    env.update(CUDA_HOME=str(cuda), CUDACXX=str(nvcc))
    paths = (str(links), str(lib), str(driver.parent))
    for variable in ('LD_LIBRARY_PATH', 'LIBRARY_PATH'):
        env[variable] = os.pathsep.join((*paths, *filter(None, [env.get(variable)])))
    env['PATH'] = os.pathsep.join((str(nvcc.parent), env.get('PATH', '')))


def prepare_environment(config: LaunchConfig, deadline: float) -> dict[str, str]:
    """Build the server subprocess environment from `config`.

    Create writable cache paths, set offline flags, and check the interpreter
    and GPU against the profile. Use the monotonic `deadline` for Python probes.
    Return the environment dict on success or raise if runtime checks fail.
    """
    if config.python_version:
        check_python(config.python, config.python_version, config.python_headers)
    env = {**os.environ, **config.environment}
    env.pop('PYTHONPATH', None)
    env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1',
               PIP_NO_INDEX='1', UV_OFFLINE='1', UV_PYTHON_DOWNLOADS='never',
               PYTHONNOUSERSITE='1', TOKENIZERS_PARALLELISM='false')
    env['PATH'] = os.pathsep.join((str(config.python.parent), env.get('PATH', '')))
    config.work_dir.mkdir(parents=True, exist_ok=True)
    for variable, name in {
        'XDG_CACHE_HOME': '.', 'HF_HOME': 'huggingface', 'TORCH_HOME': 'torch',
        'TORCHINDUCTOR_CACHE_DIR': 'torchinductor', 'TRITON_CACHE_DIR': 'triton',
        'FLASHINFER_WORKSPACE_BASE': 'flashinfer', 'CUDA_CACHE_PATH': 'cuda',
        'SGLANG_CACHE_DIR': 'sglang', 'SGLANG_JIT_CACHE_DIR': 'sglang/jit',
    }.items():
        folder = config.cache_dir / name
        folder.mkdir(parents=True, exist_ok=True)
        env[variable] = str(folder)
    if config.bundled_cuda:
        setup_bundled_cuda(config, env, deadline)
    probe = (
        'import json, torch; from importlib.metadata import version; '
        'assert torch.cuda.is_available(), "CUDA is unavailable in the selected server Python"; '
        'p = torch.cuda.get_device_properties(0); '
        'print(json.dumps({"sglang":version("sglang"),"torch":torch.__version__, '
        '"gpu":p.name,"capability":f"{p.major}.{p.minor}", "vram_bytes":p.total_memory}))'
    )
    hardware = json.loads(python_probe(config, probe, env, deadline).splitlines()[-1])
    if config.cuda_capability and config.cuda_capability != hardware['capability']:
        raise RuntimeError(f'This profile requires CUDA capability {config.cuda_capability}, '
                           f'found {hardware["capability"]}')
    print('Server runtime:', json.dumps(hardware), flush=True)
    return env


def probe_png() -> bytes:
    """Return a generated 320-by-200 RGB PNG as bytes for the image smoke test."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        """Return the PNG chunk bytes for a four-byte `kind` and payload `data`."""
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))

    header = struct.pack('>IIBBBBB', 320, 200, 8, 2, 0, 0, 0)
    pixels = (b'\x00' + bytes((20, 70, 180)) * 320) * 200
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header)
            + chunk(b'IDAT', zlib.compress(pixels)) + chunk(b'IEND', b''))


class ModelServer:
    """Own the serving process. Close it when the Kaggle session is done."""

    def __init__(self, config: LaunchConfig, process: subprocess.Popen, log_path: Path):
        """Wrap an already started `process` with its `config` and `log_path`.

        Initialize the local HTTP client. The caller owns shutdown through this
        handle. Construction does not wait for the model to become ready.
        """
        self.config = config
        self.process = process
        self.log_path = log_path
        self.opener = build_opener(ProxyHandler({}))
        self._closed = False

    @property
    def url(self) -> str:
        """Return the loopback base URL for this server."""
        return self.config.url

    def request(self, path: str, body: dict | None = None, *, timeout: float = 10,
                timings: dict | None = None):
        """Send a GET to local endpoint `path`, or a JSON POST if `body` is set.

        `timeout` is the HTTP socket timeout in seconds. Return decoded JSON,
        or `None` after a successful `/health` request. HTTP and decoding errors
        are passed to the caller.
        """
        start = time.perf_counter_ns()
        payload = json.dumps(body).encode() if body is not None else None
        req = Request(self.url + path, data=payload,
                      headers={'Content-Type': 'application/json'} if body is not None else {})
        serialized = time.perf_counter_ns()
        with self.opener.open(req, timeout=timeout) as response:
            headers_received = time.perf_counter_ns()
            data = response.read()
        received = time.perf_counter_ns()
        result = json.loads(data) if path != '/health' else None
        finished = time.perf_counter_ns()
        if timings is not None:
            timings.update(
                request_build_ms=(serialized - start) / 1e6,
                http_until_headers_ms=(headers_received - serialized) / 1e6,
                http_read_ms=(received - headers_received) / 1e6,
                response_parse_ms=(finished - received) / 1e6,
                request_total_ms=(finished - start) / 1e6,
                request_bytes=len(payload or b''), response_bytes=len(data),
            )
            if isinstance(result, dict) and isinstance(result.get('usage'), dict):
                timings['usage'] = result['usage']
        return result

    def wait_until_ready(self, deadline: float) -> str:
        """Wait for health, the expected model name, and a vision response.

        `deadline` is an absolute monotonic time in seconds. Return the text
        generated by the image smoke request. Raise if the server exits, the
        deadline expires, or the model or response fails validation.
        """
        last_error = 'health check did not run'
        while (remaining := deadline - time.monotonic()) > 0:
            if (status := self.process.poll()) is not None:
                raise RuntimeError(f'SGLang exited with status {status} before serving')
            try:
                self.request('/health', timeout=min(2, remaining))
                break
            except OSError as exc:
                last_error = str(exc)
                time.sleep(min(0.5, max(0, deadline - time.monotonic())))
        else:
            raise TimeoutError(f'SGLang did not become healthy before the startup deadline: {last_error}')

        def remaining() -> float:
            """Return seconds left before `deadline`, or raise if it has expired."""
            time_left = deadline - time.monotonic()
            if time_left <= 0:
                raise TimeoutError('SGLang image check exceeded the startup deadline')
            return time_left

        models = self.request('/v1/models', timeout=min(5, remaining()))
        if self.config.served_name not in {item['id'] for item in models['data']}:
            raise RuntimeError(f'Server did not advertise model {self.config.served_name!r}')
        request = {
            'model': self.config.served_name, 'max_tokens': 32, 'temperature': 0, 'stop': ['\n'],
            'messages': [{'role': 'user', 'content': [
                image_content(probe_png(), 'image/png'),
                {'type': 'text', 'text': 'Reply with one line containing exactly TAP Space.'},
            ]}],
        }
        if self.config.smoke_thinking is not None:
            request['chat_template_kwargs'] = {'enable_thinking': self.config.smoke_thinking}
        response = self.request('/v1/chat/completions', request, timeout=remaining())
        content = response['choices'][0]['message'].get('content')
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError('Vision smoke request did not produce text')
        return content.strip()

    def close(self) -> None:
        """Stop the owned process, or its process group on POSIX, and wait.

        Return `None`. Calling close again has no effect.
        """
        if self._closed:
            return
        self._closed = True
        if os.name == 'posix':
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        elif self.process.poll() is None:
            self.process.terminate()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            if os.name == 'posix':
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                self.process.kill()
            self.process.wait(timeout=5)

    def __enter__(self) -> ModelServer:
        """Return this server handle for use inside a `with` block."""
        return self

    def __exit__(self, *_exc) -> None:
        """Close the server on block exit and let any block exception propagate."""
        self.close()


def launch(config: LaunchConfig, startup_timeout: float = 720) -> ModelServer:
    """Start SGLang with `config` and wait for it to serve an image request.

    `startup_timeout` is the time budget in seconds for checks and readiness.
    Append process output to `serve.log` and return an open `ModelServer` handle.
    If startup fails after spawning the process, close it and raise the error.
    """
    if not math.isfinite(startup_timeout) or startup_timeout <= 0:
        raise ValueError('Startup timeout must be positive and finite')
    deadline = time.monotonic() + startup_timeout
    with socket.socket() as probe:
        try:
            probe.bind((HOST, config.port))
        except OSError as exc:
            raise RuntimeError(f'Cannot bind {config.url}: {exc}') from exc
    env = prepare_environment(config, deadline)
    if time.monotonic() >= deadline:
        raise TimeoutError('GPU checks exceeded the startup deadline')
    log_path = config.work_dir / 'serve.log'
    with log_path.open('ab', buffering=0) as log:
        process = subprocess.Popen(config.command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=os.name == 'posix')
    server = ModelServer(config, process, log_path)
    print(f'Starting SGLang at {server.url}; log: {log_path}', flush=True)
    try:
        reply = server.wait_until_ready(deadline)
    except BaseException:
        server.close()
        raise
    print(f'Model {config.served_name!r} ready. Image smoke response: {reply!r}', flush=True)
    return server


def main() -> int:
    """Read CLI options and print the dry-run command or run the server.

    Return 0 for a successful dry run, the server's exit status after serving,
    130 for an interruption, or 1 for a startup failure.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path)
    parser.add_argument('--model', type=Path, help='Mounted checkpoint directory, overriding model.path.')
    parser.add_argument('--python', type=Path, required=True, help='Python in the audited server environment.')
    parser.add_argument('--served-name')
    parser.add_argument('--port', type=int, default=8001)
    parser.add_argument('--work-dir', type=Path, default=Path('build/model-server'))
    parser.add_argument('--cache-dir', type=Path, help='Optional writable directory with matching compiled caches.')
    parser.add_argument('--startup-timeout', type=float, default=720, help='Seconds available for GPU checks and startup.')
    parser.add_argument('--dry-run', action='store_true', help='Validate paths and print the launch command without CUDA.')
    args = parser.parse_args()

    def stop(_signal, _frame):
        """Translate a termination signal into an interrupt so cleanup runs."""
        raise KeyboardInterrupt

    try:
        config = load_config(args.profile, args.python, args.model, args.served_name,
                             args.port, args.work_dir, args.cache_dir)
        if args.dry_run:
            print(shlex.join(config.command))
            return 0
        if os.name == 'posix':
            signal.signal(signal.SIGTERM, stop)
        with launch(config, args.startup_timeout) as server:
            return server.process.wait()
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError, KeyError, IndexError, TypeError, subprocess.TimeoutExpired) as exc:
        print(f'Model server: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
