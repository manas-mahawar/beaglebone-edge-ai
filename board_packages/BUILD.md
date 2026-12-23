# TensorFlow Lite for the BeagleBone Black

The official `tflite-runtime` 2.14.0 package for 32-bit ARM stops with "Illegal instruction" on this board. It was built for VFPv4 processors, and the board's Cortex-A8 has only VFPv3 and NEON. The wheel in this folder is the same version, built from the same source (Apache 2.0 licence) for the Cortex-A8.

How it was built, on Ubuntu 24.04 with `gcc-arm-linux-gnueabihf` and `g++-arm-linux-gnueabihf` 13:

1. Take the TensorFlow source at tag `v2.14.0`, and pybind11 2.11.1.
2. Take the armhf header files of Python 3.11 and NumPy 1.21 from Ubuntu 22.04.
3. Compile `glibc_shim.c`. It lets a library built with glibc 2.39 run on the board's glibc 2.36.
4. Configure `tensorflow/lite` with CMake and build the target `_pywrap_tensorflow_interpreter_wrapper`:
   - compiler flags: `-march=armv7-a+simd -mfpu=neon -mtune=cortex-a8 -mfloat-abi=hard -funsafe-math-optimizations`
   - CMake options: `-DTFLITE_ENABLE_XNNPACK=OFF -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=armv7`
   - linker flags: the compiled shim, `-static-libstdc++ -static-libgcc`
5. Put the resulting library in place of the one in the official wheel.

There are two wheels:

- `2.14.0+cortexa8.xnnpack` is the one to use. It is built with `-DTFLITE_ENABLE_XNNPACK=ON -DXNNPACK_ENABLE_ARM_BF16=OFF`, and with `-DXNNPACK_DELEGATE_ENABLE_QS8 -DXNNPACK_DELEGATE_ENABLE_QU8` added to the C++ flags. XNNPACK is a faster maths library. On the board it cuts MobileNetV2-SSD from 1053 to 702 ms.
- `2.14.0+cortexa8` is the first build, without XNNPACK, kept for comparison.

## benchmark_model

TensorFlow Lite's own benchmark program, from the same source and build folder as the XNNPACK package:
`cmake --build . -t benchmark_model`, then linked again with `-static`, so that it does not depend on the board's glibc.
