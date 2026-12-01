# FHEB: Backpropagation under Fully Homomorphic Encryption

FHEB runs neural network backpropagation directly on encrypted data. An untrusted server can fine-tune a convolutional neural network while the training images, the labels, the intermediate activations, the gradients and the updated parameters stay encrypted for the whole computation. Only the data owner holds the secret key and can decrypt the fine-tuned model.

FHEB is built on FHEON, an open-source framework for encrypted CNN inference. It reuses FHEON's CKKS context management, ciphertext packing and forward layers, and adds encrypted backward operators and an encrypted parameter update on top of them. Like FHEON, it uses the CKKS approximate homomorphic encryption scheme as implemented in OpenFHE.

---

## Key Features

* **Encrypted backward operators** for convolution, fully connected layers, average pooling, global average pooling, batch normalization, ReLU, and softmax with cross-entropy loss.
* **Encrypted gradient descent**, which updates every trainable parameter in the encrypted domain.
* **Module-level validation**: each operator runs in isolation on deterministic inputs, with an independent NumPy reference.
* **End-to-end encrypted fine-tuning** of a pretrained ResNet-20 on encrypted CIFAR-10 images.

---

## Repository Structure

```
├── CMakeLists.txt          # CMake build (MODE = ALL | MODULES | FINETUNE)
├── Dockerfile              # Multi-stage image: OpenFHE + FHEB
├── run_docker_script.sh    # Helper to build the image and run the experiments
├── LICENSE.txt             # MIT License
├── HETrainingModels/
│   ├── TrainingModules.cpp # trainModules: per-module forward/backward validation
│   └── tuneResNet20.cpp    # tuneResNet20: encrypted ResNet-20 fine-tuning step
├── include/, src/
│   ├── FHEONHEController       # CKKS context, keys, encoding, bootstrapping (from FHEON)
│   ├── FHEONANNController      # Forward inference primitives (from FHEON)
│   ├── FHEONTrainSupportController             # Rotation-key sets, approximations, encrypted constants
│   ├── FHEONTrainForwardPassController         # Encrypted forward operators
│   ├── FHEONTrainBackwardPassController        # Encrypted backward operators and parameter update
│   └── FHEONTrainStandard{Forward,Backward}... # Multithreaded versions used by tuneResNet20
├── weights/tuneresnet20/   # Pretrained ResNet-20 parameters (CSV) used as the starting point
├── exported_samples/       # 256 normalized CIFAR-10 images (0000.bin ... 0255.bin) and labels.csv
├── python/
│   ├── resnet20Model.py                     # PyTorch ResNet-20 definition
│   └── training/
│       ├── validate_modules.py              # NumPy reference for trainModules
│       ├── export_tuneresnet20_weights.py   # Checkpoint -> weights/tuneresnet20/*.csv
│       └── export_cifar10_samples.py        # CIFAR-10 -> exported_samples/
└── results/Training/       # Predicted labels written by tuneResNet20
```

---

## Requirements

| Resource | `trainModules` | `tuneResNet20` |
| :--- | :--- | :--- |
| CPU | 8+ cores | 32 cores recommended |
| RAM | 24 GB (peak about 19 GB) | 160 GB or more (peak about 128 GB) |
| Storage | 512 GB | 277 GB Required|

Software:

* Linux (tested on Rocky Linux 8.10 and Ubuntu 22.04/24.04)
* `gcc` 9+ or `clang` 10+ with C++17
* CMake 3.18+ and `make`
* OpenFHE v1.5.1
* Python 3.8+ with NumPy (for `validate_modules.py`); PyTorch and torchvision only to re-export weights or samples

---

## Installation

### Option A: Docker (recommended)

The image compiles OpenFHE and FHEB from this directory. 

```bash
./run_docker_script.sh build           # about 30 to 60 minutes
./run_docker_script.sh run-modules     # per-module validation (encrypted)
./run_docker_script.sh run-reference   # NumPy reference of the same modules
./run_docker_script.sh run-finetune    # encrypted ResNet-20 fine-tuning step on 16 images
./run_docker_script.sh run             # interactive shell in /app/build
```

| Command | Description |
| :--- | :--- |
| `build` / `build-nocache` | Build the image (OpenFHE + FHEB) |
| `run` | Interactive shell in the container |
| `run-modules [--threads N]` | Run `trainModules` under `/usr/bin/time -v` |
| `run-reference` | Run `python/training/validate_modules.py` |
| `run-finetune [--threads N] [--index I]` | Run `tuneResNet20` on images `I .. I+15` under `/usr/bin/time -v` |
| `clean` / `clean-image` | Remove the container / the container, image and build cache |

For `run-finetune`, Docker must be allowed about 250 GB of memory.

### Option B: Native build

#### 1. System dependencies

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake libomp-dev ca-certificates git python3 python3-numpy
```

#### 2. OpenFHE v1.5.1

```bash
git clone --branch v1.5.1 https://github.com/openfheorg/openfhe-development.git
cd openfhe-development && mkdir build && cd build
cmake -DBUILD_UNITTESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARKS=OFF ..
make -j$(nproc) && sudo make install
```

#### 3. FHEB

```bash
cd <repository root>
mkdir build && cd build
cmake ..                 # MODE=ALL by default
make -j$(nproc)
```

---

## Build Options

Pass options as `cmake -D<OPTION>=<VALUE> ..`.

| Option | Values | Default | Description |
| :--- | :--- | :--- | :--- |
| `MODE` | `ALL`, `MODULES`, `FINETUNE` | `ALL` | `MODULES` builds `trainModules`, `FINETUNE` builds `tuneResNet20`, `ALL` builds both |
| `SECURITY_LEVEL` | `PERFORMANCE`, `128`, `192`, `256` | `PERFORMANCE` | `PERFORMANCE` uses the parameters below (`HEStd_NotSet`); `128/192/256` use `HEStd_<n>_classic`, and OpenFHE picks the ring dimension |
| `BUILD_STATIC` | `ON`, `OFF` | `OFF` | Link the OpenFHE static libraries |
| `FHEB_NATIVE` | `ON`, `OFF` | `OFF` | Compile with `-march=native` |
| `FHEB_LTO` | `ON`, `OFF` | `OFF` | Link-time optimization |

---

## CKKS Parameters

Both executables use the same parameter set (set in `main()` of each program).

| Parameter | Value |
| :--- | :--- |
| Ring dimension | 2^15 |
| Slots | 2^14 |
| First modulus | 50 bits |
| Scaling factor | 46 bits |
| Key-switching digits (dnum) | 4 |
| Bootstrapping level budget | {3, 3} |
| Levels after bootstrapping | 12 |

---

## Running the Experiments

Run the programs from `build/`. They read and write their data through `./../<folder>`. On the first run each program generates the CKKS context and keys and serializes them to `AllHEKeys/`. Pass `--load-context` to reuse them on a later run.

Runtime options shared by both programs:

| Option | Description |
| :--- | :--- |
| `--threads N` | Cap the worker threads (and with them the peak memory) |
| `--load-context` | Load the serialized context and keys from the keys folder instead of generating them |
| `--keys-folder DIR` | Where the context and keys are stored (default `./../AllHEKeys/`) |
| `--verbose N` | Output level (0 to 2) |

### 1. Module-level validation

```bash
cd build
./trainModules
python3 ../python/training/validate_modules.py
```

`trainModules` encrypts deterministic `sin()`-based inputs, weights and upstream gradients, runs each operator once and prints the decrypted results on `[VALIDATE]` lines. `validate_modules.py` regenerates the same values and computes each module in plain NumPy, independently of the C++ code. Compare the two outputs. The optimized pooling backward operators are also checked against their reference implementations inside `trainModules` (maximum absolute difference, reported as `[MATCH]` or `[MISMATCH]`).

`trainModules` runs every module: softmax forward, cross-entropy loss, softmax with cross-entropy backward, fully connected, ReLU, batch normalization (dense and sparse upstream gradient), convolution, and average pooling. It also runs the optimized and log-depth variants of average-pooling and global-average-pooling backward, which it checks against the original implementation. Where a module has a forward pass, the forward pass is run first, because the backward pass reads what the forward pass cached.

Every operator call is measured and reported on a `[MEASURE]` line:

* **Time**: wall-clock time of that call.
* **Peak (GB)**: peak resident memory of the process while the call ran. The kernel's peak-RSS mark is reset before each call through `/proc/self/clear_refs` (Linux 4.0+). Without that, only the time is reported and the memory columns are `-1`.
* **Added (GB)**: how far that peak is above the memory already resident when the call started (keys, cached ciphertexts).

At the end it prints a summary table and writes it to `results/Training/trainModules_measurements.csv`. A full run takes about 9 minutes on a 20-thread desktop (Intel Core Ultra 7 265K) with a process peak of about 19 GB. About 15 GB of that is the bootstrapping and rotation keys. The pooling backward is by far the slowest module (about 118 s original, 70 s optimized, 24 s log-depth); every other module takes 0.03 s to 12 s.

Expected agreement with `validate_modules.py`: about 1e-6 or better for fully connected, convolution, average pooling, batch normalization and softmax with cross-entropy backward, close agreement for ReLU (Chebyshev approximation of the step), and a visible gap for softmax forward and the loss value, which use polynomial approximations of exp, 1/x and log.

The test configuration is a batch of 16, 2 input and 2 output channels, a 3 × 3 kernel on a 16 × 16 feature map, a 2 × 2 pooling window over an 8 × 8 input, a fully connected vector of size 1024, and a learning rate of 0.01.

### 2. End-to-end encrypted fine-tuning of ResNet-20

```bash
cd build
./tuneResNet20 [--index-value 0] [--weights-folder ../weights/tuneresnet20/]
```

`tuneResNet20` loads the pretrained parameters from `weights/tuneresnet20/` and encrypts 16 images (`--index-value` sets the first one) from `exported_samples/`. It then runs one training step: forward pass, softmax with cross-entropy loss, full backward pass and SGD update (learning rate 0.01). Everything after encryption stays encrypted. It prints the timing of each stage, the decrypted loss and the predicted labels, and appends the predictions to `results/Training/resnet20_predicted_outputs.txt`. Use `/usr/bin/time -v` to measure peak memory.

### Regenerating the inputs (optional)

The repository already contains the weights and samples. To regenerate them (needs PyTorch and torchvision):

```bash
# from a PyTorch checkpoint of python/resnet20Model.py
python3 python/training/export_tuneresnet20_weights.py --checkpoint <checkpoint.pth> --out-dir weights/tuneresnet20

# CIFAR-10 images in the binary format tuneResNet20 reads
python3 python/training/export_cifar10_samples.py --num-images 256 --out-dir exported_samples
```

---

## License

MIT License. See `LICENSE.txt`.
