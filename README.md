# STF Camera Detection Example

Standalone CUDASTF fan-out/fan-in example for the camera detection pattern:

```text
camera_0 -> token_0 \
camera_1 -> token_1  -> merge / association
camera_N -> token_N /
```

The executable records the STF graph once, then launches it repeatedly.

The real camera detection and merge kernels are replaced with fake `clock64()`
busy-wait kernels

## Build

By default CMake uses CPM to fetch CCCL `main`:

```bash
cmake -S . -B build
cmake --build build -j
```

Run with optional `n_cams` and `n_frames`:

```bash
./build/stf_camera_detect 8 1000
```

If you want to use another CCCL checkout:

```bash
cmake -S . -B build \
  -DCCCL_REPOSITORY="file:///path/to/cccl" \
  -DCCCL_TAG=main
```
