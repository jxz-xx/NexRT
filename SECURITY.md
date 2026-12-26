# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in NexRT (for example, path traversal in kernel build caches, unsafe deserialization, IPC permission leaks, or SGLang launch hook issues), please report it privately rather than opening a public GitHub issue.

- Use GitHub's **Private Vulnerability Reporting** feature on the repository's **Security** tab (`Security → Advisories → Report a vulnerability`), or contact the repository maintainers directly.
- Include a clear description of the issue, reproduction steps, affected model backend/version, and potential impact.

We will acknowledge receipt promptly and coordinate a fix before public disclosure.

## Operational Security Notes

- **SGLang endpoints:** When launching SGLang through repository helper scripts (e.g., PD disaggregation), only bind `0.0.0.0` on trusted internal networks or behind authenticated reverse proxies.
- **CUDA IPC directories:** When sharing GPU memory handles via `NEXRT_IPC_DIR`, use a fresh local directory created with restrictive permissions (`umask 077`).
- **JIT build caches:** Keep `NEXRT_BUILD_DIR` on a local directory writable only by the runtime user; avoid world-writable shared directories.
- **Checkpoints:** Load checkpoints only from trusted local storage (`safetensors` preferred).
