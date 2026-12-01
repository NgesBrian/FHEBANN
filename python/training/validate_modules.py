"""
Independent, per-module reference for HETrainingModels/TrainingModules.cpp.

TrainingModules.cpp runs each backward_pass_* function ONCE in isolation
against small deterministic (sin()-based, not random) inputs/weights/
upstream-gradients and prints the results under a "[VALIDATE] ..." label.
This script regenerates the EXACT same deterministic values from the same
formulas/constants and computes each module's forward+backward pass
independently in plain numpy -- no shared code with the C++ side, no
autograd. Run both programs and diff their printed values by eye.

Every formula/constant here must be kept in lockstep with
HETrainingModels/TrainingModules.cpp -- if you change one side, change both.

Expected agreement:
  - Cross-entropy+softmax, FC, Conv, AvgPool, BatchNorm backward are all
    EXACT math on the C++ side (no polynomial approximation), so these
    should match closely (CKKS noise only, ~1e-3 to 1e-2 absolute).
  - ReLU backward uses a degree-59 Chebyshev approximation of the step
    function on the C++ side vs the exact step function here -- expect
    close-but-not-identical agreement, worse near preAct ~= 0.
"""

import numpy as np

BATCH_SIZE = 16
KERNEL_WIDTH = 3
POOL_WIDTH = 2
TEST_CH_IN = 2
TEST_CH_OUT = 2
CONV_WIDTH = 16
FC_VECSIZE = 1024
AVGPOOL_SRC_WIDTH = 8


def synth_vec(size, freq, phase, scale):
    """Must match TrainingModules.cpp's synth_vec() exactly: v[i] = scale*sin(freq*(i+1)+phase), i=0..size-1."""
    i = np.arange(size)
    return scale * np.sin(freq * (i + 1) + phase)


def print_row(label, vec, n=8):
    print(f"[VALIDATE] {label}: {vec[:n].tolist()}")


# ============================== ReLU ============================== #
def validate_relu():
    print("\n===== VALIDATE: ReLU backward =====")
    vec_size = BATCH_SIZE * CONV_WIDTH * CONV_WIDTH
    pre_act = [synth_vec(vec_size, 0.031, c * 1.7, 0.8) for c in range(TEST_CH_IN)]
    grad_out = [synth_vec(vec_size, 0.047, c * 0.9 + 3.0, 0.05) for c in range(TEST_CH_IN)]

    for c in range(TEST_CH_IN):
        grad_in = grad_out[c] * (pre_act[c] > 0)
        print_row(f"relu gradInput channel {c}", grad_in)


# =========================== BatchNorm ============================ #
def validate_batch_norm():
    print("\n===== VALIDATE: BatchNorm backward =====")
    vec_size = BATCH_SIZE * CONV_WIDTH * CONV_WIDTH
    eps = 1e-5

    for c in range(TEST_CH_IN):
        gamma = 1.0 + 0.1 * c
        pre_act = synth_vec(vec_size, 0.017, c * 2.1, 1.2)
        grad_out = synth_vec(vec_size, 0.053, c * 1.3 + 2.0, 0.05)

        mean = pre_act.mean()
        var = ((pre_act - mean) ** 2).mean() + eps
        std = np.sqrt(var)
        xhat = (pre_act - mean) / std

        d_gamma = np.sum(grad_out * xhat)
        d_beta = np.sum(grad_out)
        # standard BN backward: dInput = (gamma/std) * (dy - mean(dy) - xhat*mean(dy*xhat))
        grad_in = (gamma / std) * (grad_out - grad_out.mean() - xhat * (grad_out * xhat).mean())

        print(f"  dGamma (validate_bn) channel {c}: {d_gamma:.6f}   dBeta channel {c}: {d_beta:.6f}")
        print_row(f"bn gradInput channel {c}", grad_in)


# ============= BatchNorm, sparse gradOut (real-network-density probe) ==== #
def validate_batch_norm_sparse_grad():
    """Same formula/inputs as validate_batch_norm(), but gradOut is zeroed
    past slot BATCH_SIZE (16) out of vec_size (4096) -- matching BN1's real
    signal density in the actual chain, where only the cross-entropy/softmax
    backward's first BATCH_SIZE slots are ever nonzero. See
    TrainingModules.cpp's validate_batch_norm_sparse_grad() doc comment for
    why this isolates "sparse-signal CKKS noise dilution" from "a second
    formula bug" as the explanation for growing chain-vs-plaintext mismatch
    past BN2/BN1.
    """
    print("\n===== VALIDATE: BatchNorm backward (sparse gradOut, BN1-density probe) =====")
    vec_size = BATCH_SIZE * CONV_WIDTH * CONV_WIDTH
    real_count = BATCH_SIZE
    eps = 1e-5

    for c in range(TEST_CH_IN):
        gamma = 1.0 + 0.1 * c
        pre_act = synth_vec(vec_size, 0.017, c * 2.1, 1.2)
        grad_out = synth_vec(vec_size, 0.053, c * 1.3 + 2.0, 0.05)
        grad_out = grad_out.copy()
        grad_out[real_count:] = 0.0

        mean = pre_act.mean()
        var = ((pre_act - mean) ** 2).mean() + eps
        std = np.sqrt(var)
        xhat = (pre_act - mean) / std

        d_gamma = np.sum(grad_out * xhat)
        d_beta = np.sum(grad_out)
        grad_in = (gamma / std) * (grad_out - grad_out.mean() - xhat * (grad_out * xhat).mean())

        print(f"  dGamma (validate_bn_sparse) channel {c}: {d_gamma:.6f}   dBeta channel {c}: {d_beta:.6f}")
        print_row(f"bn(sparse) gradInput channel {c}", grad_in)


# ======================== Fully Connected ========================== #
def validate_fully_connected():
    print("\n===== VALIDATE: FullyConnected backward =====")
    vec_size = FC_VECSIZE
    input_size = TEST_CH_IN
    output_size = TEST_CH_OUT

    W = np.array([[0.1 * np.sin(0.7 * (ou * 10 + inCh) + 1.0) for inCh in range(input_size)] for ou in range(output_size)])
    inputs = [synth_vec(vec_size, 0.023, inCh * 1.9, 1.0) for inCh in range(input_size)]
    grad_out = [synth_vec(vec_size, 0.061, ou * 1.1 + 4.0, 0.05) for ou in range(output_size)]

    dW = np.zeros((output_size, input_size))
    dBias = np.zeros(output_size)
    for ou in range(output_size):
        for inCh in range(input_size):
            dW[ou, inCh] = np.sum(grad_out[ou] * inputs[inCh])
        dBias[ou] = np.sum(grad_out[ou])

    print(f"  dW (validate_fc, out_c 0, all in-channels): {dW[0].tolist()}")
    print(f"  db (validate_fc, all {output_size} out-channels): {dBias.tolist()}")

    for inCh in range(input_size):
        grad_in = sum(grad_out[ou] * W[ou, inCh] for ou in range(output_size))
        print_row(f"fc gradInput channel {inCh}", grad_in)


# ========================== Convolution ============================ #
def validate_convolution():
    print("\n===== VALIDATE: Convolution backward =====")
    width = CONV_WIDTH
    kernel_size = KERNEL_WIDTH * KERNEL_WIDTH
    vec_size = BATCH_SIZE * width * width
    offsets = [-(width + 1), -width, -(width - 1), -1, 0, 1, width - 1, width, width + 1]

    W = np.zeros((TEST_CH_OUT, TEST_CH_IN, kernel_size))
    for oc in range(TEST_CH_OUT):
        for inCh in range(TEST_CH_IN):
            for k in range(kernel_size):
                W[oc, inCh, k] = 0.05 * np.sin(0.37 * (oc * 100 + inCh * 10 + k) + 1.0)
    bias = np.array([0.01 * oc for oc in range(TEST_CH_OUT)])

    inputs = [synth_vec(vec_size, 0.013, inCh * 1.5, 1.0) for inCh in range(TEST_CH_IN)]
    grad_out = [synth_vec(vec_size, 0.043, oc * 1.2 + 5.0, 0.05) for oc in range(TEST_CH_OUT)]

    # result[idx] = input[idx + offset]  <=>  np.roll(input, -offset)
    def shift(a, offset):
        return a if offset == 0 else np.roll(a, -offset)

    dW = np.zeros((TEST_CH_OUT, TEST_CH_IN, kernel_size))
    dBias = np.zeros(TEST_CH_OUT)
    for oc in range(TEST_CH_OUT):
        for inCh in range(TEST_CH_IN):
            for k, off in enumerate(offsets):
                dW[oc, inCh, k] = np.sum(grad_out[oc] * shift(inputs[inCh], off))
        dBias[oc] = np.sum(grad_out[oc])

    print(f"  dWeight (validate_conv, out_c 0, in_c 0, 3x3): {dW[0, 0].tolist()}")
    print(f"  dBias (validate_conv): {dBias.tolist()}")

    # dInput[idx'] = sum_oc sum_k W[oc,in,k] * gradOut[oc][idx'-offset_k] = sum W[..] * roll(gradOut, +offset_k)
    for inCh in range(TEST_CH_IN):
        grad_in = np.zeros(vec_size)
        for oc in range(TEST_CH_OUT):
            for k, off in enumerate(offsets):
                rolled = grad_out[oc] if off == 0 else np.roll(grad_out[oc], off)
                grad_in += W[oc, inCh, k] * rolled
        print_row(f"conv gradInput channel {inCh}", grad_in)


# ============================ AvgPool =============================== #
def validate_avgpool():
    print("\n===== VALIDATE: AvgPool backward =====")
    print("  (Value pattern check: each pooled gradient distributes as an equal")
    print("   1/4 share to all 4 positions of its 2x2 window. Exact slot-index")
    print("   alignment with the C++ side additionally depends on the forward")
    print("   avgpool's downsampling stride order, not reproduced here.)")
    src_width = AVGPOOL_SRC_WIDTH
    full_width = src_width * POOL_WIDTH
    vec_size = BATCH_SIZE * src_width * src_width

    for c in range(TEST_CH_IN):
        grad_pooled = synth_vec(vec_size, 0.029, c * 1.6, 0.1)
        grad_full = np.zeros(BATCH_SIZE * full_width * full_width)
        for b in range(BATCH_SIZE):
            block = grad_pooled[b * src_width * src_width:(b + 1) * src_width * src_width].reshape(src_width, src_width)
            full_block = np.zeros((full_width, full_width))
            for r in range(src_width):
                for cidx in range(src_width):
                    full_block[r * POOL_WIDTH:(r + 1) * POOL_WIDTH, cidx * POOL_WIDTH:(cidx + 1) * POOL_WIDTH] = block[r, cidx] / (POOL_WIDTH * POOL_WIDTH)
            grad_full[b * full_width * full_width:(b + 1) * full_width * full_width] = full_block.flatten()
        print_row(f"avgpool gradInput channel {c} (width {full_width})", grad_full, 20)


# ==================== Cross-Entropy + Softmax ======================= #
def validate_cross_entropy_softmax():
    print("\n===== VALIDATE: CrossEntropy+Softmax backward =====")
    num_classes = 3
    batch = BATCH_SIZE

    preds = [0.33 + synth_vec(batch, 0.4, c * 0.8, 0.15) for c in range(num_classes)]
    labels = np.array([i % num_classes for i in range(batch)])

    for c in range(num_classes):
        onehot = (labels == c).astype(float)
        grad_in = (preds[c] - onehot) / batch
        print_row(f"cross-entropy gradInput class {c}", grad_in, batch)


# ============================ Softmax (forward) ======================= #
def validate_softmax():
    """softmax[c][i] = exp(x[c][i]) / sum_c' exp(x[c'][i]) -- exact reference.

    C++'s he_forward_softmax approximates exp(x) with a degree-2 Taylor
    polynomial (1+x+x^2/2) and the reciprocal of the summed exponentials with
    a Chebyshev fit of 1/x over [-1,1]. A degree-2 Taylor poorly tracks the
    true exp() away from x=0, so expect a real, not tiny, gap from this exact
    reference (same spirit as the ReLU Chebyshev-vs-exact-step gap above) --
    this checks the normalization/broadcast ALGORITHM, not approximation-free
    agreement.
    """
    print("\n===== VALIDATE: Softmax forward =====")
    num_classes = 3
    batch = BATCH_SIZE

    logits = np.array([synth_vec(batch, 0.4, c * 0.8, 1.0) for c in range(num_classes)])
    exp_logits = np.exp(logits)
    softmax = exp_logits / exp_logits.sum(axis=0, keepdims=True)

    for c in range(num_classes):
        print_row(f"softmax output class {c}", softmax[c], batch)


# ============ Cross-Entropy Loss (forward, chained with Softmax) ========== #
def validate_cross_entropy_loss():
    """loss = -(1/batch) * sum_i log(pred[true_class(i)][i]), pred = exact
    softmax(logits) above (exact reference, no Taylor-exp approximation).

    C++ additionally approximates log(x) with a degree-taylorApproxDegree
    (=3 in tuneResNet20.cpp) Taylor series around x=1 (see
    taylors_approximation) on top of the softmax approximation, so expect a
    compounded, non-tiny gap here too -- this checks the loss FORMULA and the
    forward softmax->cross_entropy chain.
    """
    print("\n===== VALIDATE: Softmax + CrossEntropy loss (forward) =====")
    num_classes = 3
    batch = BATCH_SIZE

    logits = np.array([synth_vec(batch, 0.4, c * 0.8, 1.0) for c in range(num_classes)])
    exp_logits = np.exp(logits)
    softmax = exp_logits / exp_logits.sum(axis=0, keepdims=True)

    labels = np.array([i % num_classes for i in range(batch)])
    true_class_probs = softmax[labels, np.arange(batch)]
    loss = -np.mean(np.log(true_class_probs))

    print(f"  Cross-entropy loss (exact reference, single scalar): {loss:.6f}")


if __name__ == "__main__":
    validate_cross_entropy_softmax()
    validate_softmax()
    validate_cross_entropy_loss()
    validate_relu()
    validate_batch_norm()
    validate_batch_norm_sparse_grad()
    validate_fully_connected()
    validate_avgpool()
    validate_convolution()
