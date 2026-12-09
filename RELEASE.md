# Release process

1. Merge changes to `main`; confirm CI is green.
2. Run `make verify` on a clean Linux x86-64 environment.
3. For performance changes, regenerate machine characterization and benchmark artifacts. Do not promote unverified speed claims.
4. Review numerical accuracy tables, ABI/guard-page results, and the red/green performance gates.
5. Update `CHANGELOG.md` and push an annotated SemVer tag:

   ```bash
   git tag -a v0.1.0 -m "asm-ols v0.1.0"
   git push origin v0.1.0
   ```

The tag workflow verifies the project, packages `libols.so`, `libols.a`, the CLI binaries and public header into a Linux x86-64 archive, calculates SHA-256, and publishes a GitHub Release.

The archive is a native Linux x86-64 build, not a portable binary for every architecture or CPU.
