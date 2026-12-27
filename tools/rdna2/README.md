# Bob on Windows x64 with AMD gfx1030

This optional port targets Windows x64, an x86-64-v3 CPU and an RX 6900 XT. CPU rendering is the default. Run `bob devices` to check the detected HIP device. Use `bob render --gpu` for HIP software traversal or `bob render --rt` for RDNA2 hardware box and triangle intersections. The latter uses a custom traversal stack and BVH4 layout, independent of the AMD HIP RT SDK. Other GPU targets and simultaneous multi-GPU rendering are outside this build.

## Build and test

Run these commands from this directory in a PowerShell session with x64 MSVC linker tools, a Windows SDK, stable x86_64-pc-windows-msvc Rust and Python 3.12+. The tested toolchain uses Rust 1.100.1, HIP 6, AMD COMGR 2.9 from the display driver and FFmpeg for pixel comparisons. The output path must be new. A fresh cache needs curl.exe and network access. The builder checks pinned ZIP hashes before use. It never installs a program or edits the input source tree.

```powershell
$work = Join-Path $env:TEMP ("bob-" + [guid]::NewGuid().ToString("N"))
$exe = Join-Path $work 'bob.exe'
python -B build.py $exe --cache $work
& $exe devices
rustc --edition=2021 --test test_nodes.rs -o "$work\nodes.exe"
& "$work\nodes.exe"
rustc --edition=2021 --test layout.rs -o "$work\layout.exe"
& "$work\layout.exe"
python -B probe.py $exe
python -B test_model.py $exe
python -B test_through.py $exe
python -B test_lighting.py $exe
python -B test_phases.py $exe
python -B test_quality.py $exe
python -B test_sparse.py $exe
python -B test_png.py
python -B test_reuse.py $exe
curl.exe -fsSL https://codeload.github.com/Bndrwe/bob/zip/refs/tags/v1.0.1 -o "$work\bob101.zip"
python -B verify.py "$work\rt.csv" --exe $exe --archive "$work\bob101.zip" --rt
python -B verify.py "$work\hip.csv" --exe $exe --archive "$work\bob101.zip"
```

Pass `--baseline PREVIOUS_EXE` to test_model.py for additional checks of parallel evaluation, errors, shadowed names, separated solids and nearly touching geometry. The verifier compares each GPU path with CPU renders. External HDR maps are excluded. The probe disassembles the embedded code objects, checks for hardware instructions only in the RT module and runs known box and triangle rays. Recompiles can change PE or ELF metadata. Use compare_build.py to inspect code sections.

## Modeling

These changes apply only to the Windows compatibility build. An independent convex bevel change is proposed separately in [PR 125](https://github.com/Bndrwe/bob/pull/125). optimize.py makes checked edits to generated modules, keeping upstream input files intact. This build does not run the Rattle prover.

* model.rs prepares independent literal bevels and gears on up to eight workers. The caller evaluates outer transforms, assignments and diagnostics in source order. Functions, shadowed rim/all selectors and unsupported expressions use serial evaluation. Keyword aliases come from the upstream table. Mesh ownership is transferred where possible.
* disjoint.rs verifies separation at every level of the balanced merge, then checks topology. Overlap, uncertain boundaries or a required repair keep the original boolean path.
* An optional `chord_error` on cyl, cone, pipe, sphere and torus raises the circular segment count. For example, `piece = cyl(10,2,chord_error=0.005)` uses 100 sides. Explicit and default segment counts remain lower bounds. The parameter is a positive finite sagitta in local units per generating circle, before scaling, up to 4096 segments per full circle. It does not bound total error on a surface or subsequent CSG operations. Omit it to retain compatibility with upstream scripts.

through.rs automatically groups 8–1024 well-separated cutters passing completely through a convex Z-aligned prism. It checks caps, sides, convexity, clearances, volume, area, topology and bounds. The grouped subtraction uses no displacement retry. A second path joins non-overlapping translated copies of a primitive by checking individual bounds. Unsupported geometry falls back to the original implementation. A successful batch may change triangulation and affect downstream face selection. Set the environment variables `BOB_SERIAL_CUTS` and `BOB_SERIAL_PLACEMENTS` to disable the respective optimizations. Unset them to restore normal operation.

## Rendering

Set `BOB_GPU_TIMES=1` for phase durations in milliseconds on stderr. Unset it to restore quiet operation.
`render_call` includes scene preparation, packing, HIP, cleanup and channel conversion. Encoding and writing follow it.
`bvh` includes bounds, SAH, reordering and node pairs. HIP warmup starts at evaluation and only the wait after packing is timed.
`alloc`, `h2d` and `rt_unpack` are nested in `buffers_and_copy`. Do not add them to the enclosing duration.
On the RT path only nine coordinate words per triangle cross the bus. A separate kernel writes the 64-byte hardware format,
including the repeated corner and the primitive ID in leaf order. The path buffer is scratch space until tracing starts.
Small pictures with many triangles use slabs and at most 4 MiB of extra scratch. No coordinates are quantized.
`h2d` measures the wall time of the host-to-device copy calls within `buffers_and_copy`. The byte counts exclude work buffers.
The JSON `upload` value also includes device selection, module loading, allocation and kernel lookup.

tree.rs links independently built SAH subtrees without changing primitive order. GPU rendering skips CPU-only SIMD packing. winhip.rs overlaps first allocation with CPU preparation and limits outstanding short trace tiles to eight on the same stream. rt_walk.hip inlines the traversal routine. Floating-point intersection differences between CPU, HIP and RT are expected.

### Camera and lighting sequences

For a multi-frame GPU render, the command can retain the last host BVH, packed geometry on the GPU and the loaded module.
It compares vertex bits, face boundaries and indices, part order, smooth angles and effective rounding radii.
Camera, lights, materials, images, ground and emissive sampling data are rebuilt on each frame.
If enabling or disabling the studio rig crosses the four-light threshold, the renderer swaps
the sampling module without retransmitting the geometry.
Changing geometry releases the old entry before the rebuild. A key over 64 MiB disables retention for the rest
of the sequence. Single frames take no snapshot. Nothing is written to a persistent cache.
The render line reports `geometry_cache=off`, `miss` or `hit` for the last frame. Set `BOB_NO_REUSE=1`
for a comparison without reuse. On a hit the trace still runs, and the transfer count includes only updated data.

The PNG writer limits match history to the DEFLATE window. Large images can be encoded in parallel where two
absent three-byte strings establish a safe token boundary. The emitted stream is independent of thread count.

### Optional quality mode

`bob render --rt --quality --scene --spp 64 --out still.png model.pipe` uses full light sampling.
It also works with `--gpu`. The CLI rejects combinations with CPU, balanced and preview.
The command respects the scene's denoise, exposure, bloom and transparency settings.

* The camera stratifies both axes on a near-square grid when the sample count permits, falling back to the scrambled Sobol pair otherwise. Direction draws start on pair boundaries. The quality module uses the first 64 low-discrepancy dimensions before the PCG fallback. See [pbrt on padded Sobol sampling](https://www.pbr-book.org/4ed/Sampling_and_Reconstruction/Sobol_Samplers).
* With denoising enabled, four [edge-aware wavelet passes](https://cg.ivd.kit.edu/publications/pubhanika/2010_atrous.pdf) compare mean normals, albedo and luminance. If at least four similar pixels in a 3×3 neighbourhood show substantial variance, the first two passes widen to 5×5. The last pass limits corrections using the pixel's standard error and a capped estimate from the neighbourhood. This helps when a pixel has missed a rare light path and its own variance is zero. Coverage stays unfiltered. Compare fine highlights with a high-sample raw image.
* `test_sparse.py` renders a room lit through a side opening. It checks the error against an independent 1024-sample reference at two seeds on both backends.
* Use `render(denoise=false)` to isolate sampling. For a speed-only comparison omit `--quality` and run `python -B test_pipeline.py PREVIOUS_EXE NEW_EXE` to compare the decoded pixels.

### Multi-light rendering

The default sampler still visits every light. For a GPU render with at least four lights the CLI also accepts `--light-mode balanced` and `--light-mode preview`. The render log records the effective mode. Both alternatives work with either `--gpu` or `--rt`. Each backend and mode has a separate embedded module to keep their sampling implementations independent. The new samplers trade noise for time.

* **full** samples each direct source per surface hit.
* **balanced** draws the original four unoccluded light samples per group. In reservoir.hip it chooses a single shadow ray with probability proportional to each candidate's estimated contribution, then divides the original *visible and clamped* term by its selection probability. Per-light MIS remains intact and shadow selection uses a separate key to avoid perturbing the BSDF sampler.
* **preview** in lighting.hip picks a single source per group of four. A per-pixel randomized offset cycles through the four sources over each block of four global samples. The contribution is scaled after clamping. For both new modes, incomplete groups, mesh emitters and environment maps retain individual sampling. Use full sampling to preserve the original noise behavior.

## Synthetic benchmark

Run the first two statements of `bench_plate.pipe` to measure just the plate, then render the complete eight-light scene. Leave `BOB_SERIAL_CUTS` and `BOB_SERIAL_PLACEMENTS` unset for this test. The plate has 451 through holes. The expected result is a single watertight shell of genus 451 with volume 1.29267687 and area 53.94545469.

```powershell
Get-Content -Encoding UTF8 -TotalCount 3 .\bench_plate.pipe | & $exe eval --full --scene --strict -
foreach ($mode in 'full','balanced','preview') {
    & $exe render --full --scene --strict --rt --light-mode $mode --out "$work\plate-$mode.png" .\bench_plate.pipe
}
```

Use `eval_ms` for the first command. For the renders, compare `elapsed_ms` for evaluation through output, or the logged `trace` for path tracing alone. Subtracting `eval_ms` excludes the part of GPU initialization that overlaps evaluation. Use `--gpu` in place of `--rt` for software traversal. The plate render uses 24 samples per pixel, six bounces and no denoising. At a fixed sample count the new modes can have visibly more noise.

## Sources and notices

* [Bob](https://github.com/Bndrwe/bob/tree/3c2834d1320663c1dc3793695a2037b6932c6266), MIT, including tools/metal/compat.py and lanes.rs.
* [HIP implementation by BenjaminHornung](https://github.com/BenjaminHornung/bob/tree/99446706a106ef596d0bf2ba6ff1d751d3d2951e/tools/rocm), MIT, [PR 104](https://github.com/Bndrwe/bob/pull/104). Scene packing and device code are adapted to the Windows driver, SAH traversal and eight gfx1030 modules. Glass and ripple corrections and checks draw on [YichengQiao/bob](https://github.com/YichengQiao/bob/commit/fe5dda87debcf66ce93cb96c9d6dedcbd012e753).
* [olekspa Windows port v1.0.0](https://github.com/olekspa/rattle-blender-win64/tree/v1.0.0), Apache-2.0, modified for slot, washer, export and Windows paths. Keep the original license and notices when distributing an executable with these additions.
