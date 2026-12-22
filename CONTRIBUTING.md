# Contributing

Small, single-operation pull requests are the easiest to review. For anything that changes an
existing API or convention, open an issue first.

## Adding an operation

1. **Compose it from Burn tensor operations** in `src/ops/`, `src/losses/` or
   `src/augmentation/`, so gradients come from autodiff. Re-export it in `src/lib.rs`.
2. **Follow Kornia's defaults.** If you differ on purpose, say so in the docs and in the
   README's table of differences.
3. **Document** shapes, conventions and when it panics.
4. **Add a reference case** to `tests/fixtures/generate_kornia.py` and check it in
   `tests/kornia_parity.rs`. This covers outputs and gradients. If Kornia has no equivalent, use
   `central_diff` from `tests/common/mod.rs` to check gradients.
5. **Add edge cases**: non-square images, more than one batch and channel, 1x1 inputs.

Regenerating the references needs Python; running the tests does not. The commands are at the top
of `generate_kornia.py`. The script is seeded, so append new cases at the end to leave the
existing ones unchanged.

## Before you open a pull request

```bash
cargo fmt --all
cargo clippy --all-targets -- -D warnings
cargo test
```

If you have a GPU, a run with `BURN_KORNIA_BACKEND=wgpu cargo test --features wgpu` is welcome.
Mention the hardware in the pull request.

AI tools are fine to use. You are still the author: understand the change and be ready to explain
it.

Contributions are dual-licensed under MIT and Apache-2.0, like the rest of the project.
