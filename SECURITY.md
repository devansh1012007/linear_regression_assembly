# Security Policy

This repository contains handwritten assembly, a C ABI, parsers, and command-line tools. Relevant reports include memory-safety defects, out-of-bounds reads or writes, unsafe parser behavior, ABI corruption, executable-stack issues, and vulnerable dependencies.

## Reporting

Please do not disclose exploit details or sensitive system data in a public issue.

Use GitHub **Private vulnerability reporting / Security Advisories** when enabled. If it is not enabled, contact the maintainer through the GitHub profile to arrange a private channel.

Include the affected commit, build configuration, CPU/toolchain context where relevant, impact, and a minimal reproduction that does not expose private data.

## Security expectations

- Preserve bounds checks, guard-page coverage, NX-stack checks, and parser validation.
- Treat all input files and CLI arguments as untrusted.
- Do not commit sensitive datasets or private system details.
- Run new low-level tests under the project's documented verification gates.

## Supported versions

The default branch is the active development line. No formal release-support or response-time SLA is currently published.