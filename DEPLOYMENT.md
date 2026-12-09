# Distribution and integration guide

asm-ols is a native numerical library and CLI, not a long-running hosted service. Its deployment path is therefore versioned binary distribution rather than server deployment.

## Release artifacts

A successful SemVer tag publishes a Linux x86-64 archive containing:

- `libols.so` and `libols.a`
- `asm-ols` and `asm-ols-fs`
- `include/ols.h`
- numerical and architecture documentation
- SHA-256 checksum file

## Consumer integration

1. Download a specific release asset.
2. Verify its checksum.
3. Install the header and library in a controlled prefix.
4. Link using the documented C ABI and the required system dependencies.
5. Run a small reference dataset through the consuming application and compare against a trusted numerical implementation.

The binaries target Linux x86-64. Rebuild from source for other platforms, toolchains, or CPU deployment requirements. The project does not currently publish a hosted API or language-specific package-manager release.
