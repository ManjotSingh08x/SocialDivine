# Evaluation environment (from the organizers)

This is what the competition organizers have told us about the evaluation hardware, software, Docker image and data, as received on 2026-11-02. Everything outside the last section is their information. The last section, **Our notes on implications**, is our interpretation.

## Docker base image

- The base image contains only the system stack for the evaluation hardware. It's a logistical measure to standardise execution across teams on common hardware, and doesn't restrict the choice of method or affect its performance.
- Build your own image **`FROM` the published base image**, then install the libraries your solution needs. The base image bundles no libraries; any library may be used as long as its licence terms are followed.
- Code, model weights and other files don't need to be built into the image. They can be **mounted into the container at run time**, along with the map tiles and UAV images.
- The exact mount layout and submission process will be shared with the evaluation script.
- **There is no network access during evaluation.** Everything the solution needs must be in the image or in the mounted files.
- An optional example Dockerfile in the starter kit will install the recommended PyTorch build for the Jetson GPU.

**Timeline, as stated:** the base image by "end of this week" (as of 2026-11-02), and an evaluation script for testing interfaces before the mid-term.

## Hardware and software versions

| Item | Version |
|---|---|
| Hardware | NVIDIA Jetson Orin NX 16 GB (arm64) |
| JetPack / L4T | JetPack 6.x (6.1 or later) / L4T R36.4 |
| OS | Ubuntu 22.04 |
| Python | 3.10 |
| CUDA | 12.6 |
| cuDNN | 9.3 |
| TensorRT | 10.3 |
| Recommended | PyTorch 2.8.0 + torchvision 0.23.0 (CUDA 12.6 builds) |

- Libraries must run on arm64 with these JetPack/CUDA versions.
- A newer Python version is allowed, but ready-made GPU builds of PyTorch for the Jetson exist only for Python 3.10. With any other version, PyTorch runs on the CPU unless the GPU libraries are built from source, and the image must still run on the base image.
- When developing on a PC, use Python 3.10 and CUDA 12.6 builds of the libraries, so the code moves to the Jetson with minimal changes.
- **TensorRT engines must be built on the target hardware**, not on a PC.

## Data

**Reference data:** start development and validation with the lower-altitude data already provided. Data for higher altitudes will be released gradually, subject to availability.

**Satellite imagery** (tentative; may change once the vendor delivers the imagery):

| Property | Value |
|---|---|
| Satellite | Cartosat-3 |
| Band | Panchromatic, 1 band |
| GSD | 0.28 m |
| Bit depth | 11-bit values stored in a 16-bit GeoTIFF |
| Ortho-rectified | Yes |
| GCPs | Without GCPs |

**Models:** using DINOv3 is allowed.

## Our notes on implications

These are our reading of the above, not organizer statements.

- **Base image.** Our in-house tools (`random-input-profile/`) use `dustynv/l4t-pytorch:r36.4.0` as a stand-in. The submission image must build `FROM` the organizers' base image, so pin PyTorch 2.8.0 and torchvision 0.23.0 to match the recommended stack.
- **Nothing can be downloaded at evaluation time.** That rules out `torch.hub` fetching model code, and weight downloads such as `USE_WEIGHTS=1` in `random-input-profile`. Model code must be in the image, and weights in the image or the mounts.
- **Single-band imagery.** The candidate encoders expect 3-channel input, so the panchromatic band must be replicated to 3 channels or the encoder's first layer adapted. The UAV queries are thermal; how their channels are prepared is the preprocessing team's call.
- **11-bit values.** Normalise by 2047, not 255. Check the actual value range once the imagery arrives.
- **GSD.** The native 0.28 m is finer than the finest pyramid level in `config.yaml` on the `Blastoise` branch (0.5 m).
- **Ortho-rectification.** "Ortho-rectified: yes" contradicts the earlier reading in `plan.md` (`Blastoise` branch, ADR-012 item 9) that the reference is not orthorectified. Re-check this when the imagery arrives.
- **TensorRT.** Any TensorRT engine has to be built on the Orin NX itself (TensorRT 10.3), e.g. as a first-run or build-time step inside the image on the device.
