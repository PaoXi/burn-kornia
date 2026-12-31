# Browser demos

- <https://paoxi.github.io/burn-kornia/>: tilt a card by its corners, and gradient descent learns
  the perspective transform that undoes it, as in
  [`examples/straighten.rs`](../examples/straighten.rs).
- <https://paoxi.github.io/burn-kornia/depth.html>: gradient descent learns the depth of a scene
  from three photos, and the photo turns into 3D. It runs the code of
  [`examples/depth_from_photos`](../examples/depth_from_photos). It also takes three photos of your
  own. They are not uploaded. The result can be saved as a 3D file (`.glb`).

They are compiled to WebAssembly, with Burn's WGPU backend running on WebGPU.

## Build

```bash
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked
./build.sh
python3 -m http.server --directory dist
```

Then open <http://localhost:8000>. WebGPU works on `localhost` and over HTTPS only.

The version of `wasm-bindgen-cli` must be the one in `Cargo.toml`.

## Test

```bash
cargo test --release -- --ignored --nocapture
```

runs the same code natively on 60 random tilts within the range of the page, and checks that each
one ends up straight. It also learns the depth of 60 random scenes, once with known camera
positions and once with cameras held by hand, whose positions it has to find. It needs a GPU.

The page has been run in Chrome on Linux and Android, and in Firefox 162 on Linux. Firefox does not
turn WebGPU on by default there yet: set `dom.webgpu.enabled` and `gfx.webgpu.ignore-blocklist` to
`true` in `about:config`.

## Files

- `src/lib.rs`: the card demo. `index.html` is its page.
- `src/depth.rs`: the depth demo. `depth.html` is its page, and `view3d.js` draws the 3D view.
  `glb.js` writes the 3D file; `node --test tests/glb.test.mjs` checks it.
- `src/browser.rs`: the JavaScript bindings.
- `style.css`, `common.js`: shared by the pages.

Three things differ from native code. The program must call `__wasm_call_ctors` once when it
starts, or every call from JavaScript repeats all static constructors, which makes the demo around
25 times slower. The device must be created with
`Device::wgpu_options().init_async()`, and results must be read with `into_data_async`, because a
browser cannot block while it waits for the GPU. For the same
reason, use `canny_async` and `get_tps_transform_async` from `burn-kornia` here.

The page is published by [`pages.yml`](../.github/workflows/pages.yml) on every push to `main` that
changes it or the library.
