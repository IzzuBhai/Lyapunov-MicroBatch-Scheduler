# Lyapunov Micro-Batch Scheduler

A PyTorch-based project exploring GPU profiling, model parallelism, inter-GPU communication, and micro-batch scheduling using multiple GPUs.

## Week 1 – GPU Profiling and Model Parallelism

### 1. Project Overview

The objective of Week 1 is to understand how deep learning workloads behave across multiple GPUs, identify communication overhead, and investigate how model partitioning and micro-batching affect execution time.

The experiments use a 12-layer Transformer Encoder implemented using PyTorch and executed on two NVIDIA T4 GPUs through Kaggle.

### 2. Model Configuration

| Parameter | Value |
|---|---:|
| Architecture | Transformer Encoder |
| Number of layers | 12 |
| Hidden dimension | 512 |
| Attention heads | 8 |
| Feed-forward dimension | 2048 |
| Batch size | 8 |
| Initial sequence length | 128 |
| Hardware | NVIDIA T4 x2 |
| Framework | PyTorch |

---

## 3. Experiments and Results

### Step 2 – GPU Timing

Compared three approaches to measuring GPU execution time:

- Asynchronous timing using `time.time()`.
- Synchronized timing using `torch.cuda.synchronize()`.
- CUDA event-based timing.

| Measurement | Result |
|---|---|
| Incorrect asynchronous timing | Pending |
| Synchronized timing | Pending |
| CUDA event timing | Pending |

**Observation:** GPU operations are asynchronous. Python can continue executing before the GPU finishes its work. Synchronization ensures that the GPU completes the operation before the stopwatch stops.

### Step 3 – Forward and Backward Pass

Measured the execution time of the forward pass and combined forward and backward passes.

The backward pass calculates gradients required for updating model parameters.

### Step 4 – GPU Memory Profiling

Measured baseline memory, peak memory, and additional memory consumption during forward and backward execution.

### Step 5 – GPU-to-GPU Communication

Measured the cost of transferring tensors between GPU 0 and GPU 1.

| Transfer size | Transfer time | Bandwidth |
|---|---|---|
| 1 MB | Pending | Pending |
| 256 MB | Pending | Pending |

**Observation:** Transfers involve communication overhead. Larger transfers can achieve better effective bandwidth because fixed startup latency becomes less significant.

### Step 6 – Sequence Length Experiments

Investigated the effect of increasing sequence length while keeping the batch size at 8.

| Sequence length | Forward (ms) | Forward + Backward (ms) | Peak Memory (MB) |
|---:|---:|---:|---:|
| 128 | 27.72 | 82.37 | 1130.55 |
| 512 | 119.08 | 385.57 | 2584.05 |
| 1024 | 274.26 | 1022.89 | 4509.47 |

**Observation:**

Increasing sequence length significantly increases both execution time and GPU memory consumption.

At sequence length 1024, forward execution takes approximately 274 ms, compared with approximately 28 ms at sequence length 128.

The increased memory requirement is mainly associated with larger intermediate activations and attention-related computation.

### Step 7 – Two-GPU Model Parallelism

Distributed the 12-layer Transformer across two GPUs using a 6/6 split.

- GPU 0: First six layers.
- GPU 1: Remaining six layers.

| Configuration | Execution time |
|---|---:|
| Single GPU | 30.28 ms |
| Two GPUs (6/6) | 25.17 ms |

**Observation:**

The two-GPU implementation was approximately 16.9% faster than the single-GPU implementation in this experiment.

However, the implementation is sequential. GPU 1 waits for GPU 0 to finish its stage and transfer the intermediate activations.

This means both GPUs are not continuously working simultaneously.

### Step 8 – Balanced vs Unbalanced Model Partitioning

Compared two model partition configurations.

| Metric | 6/6 Split | 10/2 Split |
|---|---:|---:|
| GPU 0 stage time (ms) | 15.76 | 25.35 |
| GPU 1 stage time (ms) | 14.47 | 3.92 |
| Pipeline time (ms) | 23.48 | 26.90 |
| Stage imbalance | 0.082 | 0.845 |

**Observation:**

The 6/6 split performs better because the workload is distributed more evenly across the GPUs.

In the 10/2 split, GPU 0 processes ten layers while GPU 1 processes only two.

Consequently, GPU 1 finishes its work much earlier and remains idle while waiting for GPU 0.

Equal layer counts do not necessarily guarantee equal execution times because different layers and hardware operations can have different computational costs.

### Step 9 – Micro-Batch Experiments

Investigated the effect of dividing a batch of 8 examples into smaller micro-batches.

| Micro-batches | Execution time (ms) | Speedup vs 1 micro-batch |
|---:|---:|---:|
| 1 | 23.73 | 1.00x |
| 2 | 19.72 | 1.20x |
| 4 | 31.70 | 0.75x |
| 8 | 57.06 | 0.42x |

**Observation:**

Two micro-batches produced the best result, with approximately 1.20x speedup over one micro-batch.

However, increasing the number of micro-batches to four or eight made execution slower.

This happens because very small micro-batches introduce additional overhead, including repeated operation launches and communication.

The current implementation processes micro-batches sequentially. It does not yet overlap computation between the two GPUs.

### Step 10 – PyTorch Profiler

Used PyTorch Profiler to identify the most expensive operations during forward and backward execution.

**Top 5 profiler operations (sorted by CUDA time):**

| Operation | CUDA total |
|---|---:|
| `aten::mm` | 65.499 ms |
| `evaluate_function: AddmmBackward0` | 45.307 ms |
| `AddmmBackward0` | 43.908 ms |
| `aten::linear` | 33.029 ms |
| `volta_sgemm_128x64_tn` | 31.951 ms |

**Observation:**

Matrix multiplication and linear operations account for a significant portion of the GPU execution time.

The backward pass also contributes considerably to the overall computation cost.

This indicates that matrix operations and gradient calculations are important areas to consider when optimising Transformer execution.

---

## 4. Answers to Assignment Questions

### Q1. Why do we run the model a few times before starting the stopwatch?

We perform warmup iterations to reduce the impact of initial execution overhead.

The first few executions may involve CUDA initialisation, memory allocation, kernel loading, and other setup operations.

Warmup helps ensure that the measurements represent normal execution rather than initial setup overhead.

### Q2. Why does `time.time()` give a wrong answer on a GPU, and what fixes it?

GPU operations are asynchronous. When Python launches an operation, it does not necessarily wait for the GPU to finish.

Therefore, `time.time()` may stop measuring before the GPU completes the computation.

Using `torch.cuda.synchronize()` forces the GPU to finish pending operations before the stopwatch stops.

CUDA events provide another accurate way to measure GPU execution time.

### Q3. Was the backward pass about twice the forward pass?

At sequence length 128, the forward time was approximately 27.72 ms, while forward plus backward took approximately 82.37 ms.

The estimated backward time is:

82.37 - 27.72 = 54.65 ms.

This is approximately 1.97 times the forward-pass time.

Therefore, the backward pass took roughly twice as long as the forward pass in this measurement.

### Q4. What happens to time and memory when sequence length gets longer?

Both execution time and memory consumption increase significantly.

For example, increasing sequence length from 128 to 1024 increased forward execution time from approximately 27.72 ms to 274.26 ms.

Peak memory also increased from approximately 1130.55 MB to 4509.47 MB.

This is because longer sequences require more computation and larger intermediate tensors.

### Q5. Is copying data between GPUs cheap or expensive compared with running the model?

The GPU transfer measurements for 1 MB and 256 MB have not yet been added.

The transfer time and bandwidth results will be used to determine the communication overhead relative to model execution.

### Q6. Did splitting the model across two GPUs make it faster or slower? What is GPU 0 doing while GPU 1 works?

The 6/6 two-GPU split took approximately 25.17 ms, compared with 30.28 ms on one GPU.

Therefore, the two-GPU implementation was faster in this experiment.

However, execution is sequential. While GPU 1 processes its assigned layers, GPU 0 is mostly idle.

An overlapped pipeline would allow GPU 0 to process another micro-batch while GPU 1 processes the previous one.

### Q7. In the 10/2 split, what is GPU 1 doing most of the time? Which split is better and why?

In the 10/2 split, GPU 1 processes only two layers and finishes much earlier than GPU 0.

It spends most of the remaining time waiting for GPU 0.

The 6/6 split is better because it distributes the workload more evenly.

The measured stage imbalance was approximately 0.082 for the 6/6 split and 0.845 for the 10/2 split.

Equal layer counts do not always mean equal execution time because computational workloads can differ.

### Q8. How did micro-batch count change the time? Did more micro-batches always help?

No. More micro-batches did not always improve performance.

Two micro-batches achieved the best execution time of approximately 19.72 ms.

Four and eight micro-batches were slower, taking approximately 31.70 ms and 57.06 ms respectively.

For both GPUs to work simultaneously, computation needs to be overlapped. GPU 0 should process the next micro-batch while GPU 1 processes the previous micro-batch.

Very small micro-batches can add overhead through repeated kernel launches, communication, and reduced computational efficiency.

### Q9. What are the top operations in the profiler, and what does that tell you about where the time goes?

The top operation was `aten::mm`, with approximately 65.50 ms of CUDA time.

Other expensive operations included backward matrix operations, linear operations, and the `volta_sgemm_128x64_tn` GPU kernel.

This indicates that matrix multiplication, linear transformations, and gradient computation account for a substantial part of the execution time.

---

## 5. Key Learnings

The Week 1 experiments demonstrate several important concepts:

1. GPU execution must be measured with proper synchronization.
2. Longer sequence lengths increase computation time and memory consumption.
3. GPU-to-GPU communication introduces additional overhead.
4. Model partitioning affects execution time and stage imbalance.
5. Equal layer distribution can help balance workloads.
6. Increasing micro-batch count does not automatically improve performance.
7. Matrix multiplication and backward operations are major contributors to Transformer execution time.
8. Sequential model parallelism does not fully utilise both GPUs simultaneously.

## 6. Future Work

The experiments in Week 1 establish the baseline for further optimisation.

Future work will focus on:

- Implementing overlapped pipeline execution.
- Improving GPU utilisation across pipeline stages.
- Investigating dynamic micro-batch scheduling.
- Exploring Lyapunov-based scheduling decisions.
- Evaluating throughput, latency, and resource utilisation.

## 7. Technologies Used

- Python
- PyTorch
- CUDA
- NVIDIA T4 GPUs
- Kaggle Notebooks
- Git and GitHub

**Project:** Lyapunov Micro-Batch Scheduler  
**Current Stage:** Week 1 – GPU Profiling and Model Parallelism