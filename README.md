# Advanced Parallelism & Synchronization for SpMV in Rust

Performance analysis of Sparse Matrix-Vector Multiplication (SpMV) using advanced parallelism techniques, synchronization mechanisms, and executors in Rust.

**Repository**: [https://github.com/BigDataULPGC-Lukasz-Stolzmann/BigDataAssignment3](https://github.com/BigDataULPGC-Lukasz-Stolzmann/BigDataAssignment3)

## What is this?

This project explores advanced optimization techniques for SpMV operations beyond basic parallelization:

1. **Block-based Parallelism** - Work stealing with configurable block sizes
2. **Atomic Operations** - Lock-free synchronization for cache-friendly access
3. **Streaming/Chunked Processing** - Improved cache locality
4. **Custom Thread Pool** - Manual thread management with crossbeam scopes
5. **Hybrid Dynamic Load Balancing** - Work distribution based on row complexity

## Quick Start

```bash
cd rust_spmv_advanced

# Run all benchmarks
cargo run --release
```

## Results

On Apple M3 Pro (12 cores):

| Implementation | Time (ms) | GFLOP/s | Bandwidth (GB/s) | Speedup vs Serial |
|---------------|-----------|---------|------------------|-------------------|
| **1. Serial (baseline)** | **1.565** | **2.684** | **22.821** | **1.0×** |
| **2. Rayon Basic Parallel** | **0.502** | **8.373** | **71.201** | **3.1×** |
| **3. Block Parallel (256)** | **0.576** | **7.296** | **62.039** | **2.7×** |
| 3. Block Parallel (512) | 0.706 | 5.950 | 50.594 | 2.2× |
| 3. Block Parallel (1024) | 0.629 | 6.673 | 56.742 | 2.5× |
| 3. Block Parallel (2048) | 0.591 | 7.106 | 60.430 | 2.6× |
| 4. Atomic-based Optimized | 1.448 | 2.901 | 24.669 | 1.1× |
| 5. Streaming Chunks (128) | 0.707 | 5.938 | 50.498 | 2.2× |
| 5. Streaming Chunks (256) | 0.685 | 6.135 | 52.167 | 2.3× |
| **5. Streaming Chunks (512)** | **0.664** | **6.323** | **53.770** | **2.4×** |
| 5. Streaming Chunks (1024) | 0.743 | 5.651 | 48.050 | 2.1× |
| 6. Custom ThreadPool (12) | 1.218 | 3.449 | 29.326 | 1.3× |
| 7. Hybrid Dynamic Load Balance | 2.818 | 1.491 | 12.676 | 0.6× |

## Key Findings

### What Worked Well

1. **Rayon Basic Parallel (WINNER)** - 3.1× speedup, 71.2 GB/s bandwidth
   - Simple, effective, leverages Rayon's work-stealing scheduler
   - Best performance with minimal code complexity

2. **Block-based Parallelism** - 2.7× speedup with 256 block size
   - Good balance between parallelism overhead and cache utilization
   - Smaller blocks (256) performed better than larger ones

3. **Streaming Chunks** - 2.4× speedup with 512 chunk size
   - Improved cache locality through chunked processing
   - Medium chunk sizes (512) provided best results

### What Didn't Work

1. **Atomic Operations** - Only 1.1× speedup
   - Atomic overhead negates benefits
   - Unnecessary for this write-once pattern
   - Better suited for concurrent read-modify-write scenarios

2. **Custom Thread Pool** - Only 1.3× speedup
   - Manual synchronization (Mutex) adds overhead
   - Rayon's work-stealing is more efficient
   - Demonstrates importance of using optimized libraries

3. **Hybrid Dynamic Load Balancing** - 0.6× SLOWER than serial
   - Overhead of analyzing row complexity exceeds benefits
   - Only useful for highly imbalanced matrices
   - This matrix has relatively uniform row distribution

## Architecture & Implementation

### 1. Block-based Parallelism (src/main.rs:55-80)
```rust
y.par_chunks_mut(block_size)
    .enumerate()
    .for_each(|(block_idx, y_chunk)| {
        // Process block
    });
```
- Uses Rayon's `par_chunks_mut` for automatic work stealing
- Configurable block sizes: 256, 512, 1024, 2048
- Reduces scheduling overhead vs per-row parallelism

### 2. Atomic Operations (src/main.rs:84-110)
```rust
let y_atomic: Vec<AtomicUsize> = y.iter()
    .map(|&v| AtomicUsize::new(v.to_bits() as usize))
    .collect();
```
- Lock-free writes using atomics
- Relaxed ordering for independent writes
- Demonstrates atomic synchronization patterns

### 3. Streaming/Chunked Processing (src/main.rs:114-143)
```rust
y.par_chunks_mut(chunk_size)
    .enumerate()
    .for_each(|(chunk_idx, y_chunk)| {
        // Process chunk with better cache locality
    });
```
- Cache-friendly data access
- Tested chunk sizes: 128, 256, 512, 1024
- Similar to block parallel but optimized differently

### 4. Custom Thread Pool (src/main.rs:147-247)
```rust
thread::scope(|s| {
    for thread_id in 0..num_threads {
        s.spawn(move |_| {
            // Manual thread work distribution
        });
    }
}).unwrap();
```
- Uses crossbeam scoped threads for safe borrowing
- Manual work partitioning
- Demonstrates low-level concurrency control

### 5. Hybrid Dynamic Load Balancing (src/main.rs:249-313)
```rust
let row_work: Vec<usize> = (0..nrows)
    .map(|i| A.outer_view(i).map(|row| row.nnz()).unwrap_or(0))
    .collect();
```
- Analyzes per-row computational cost
- Distributes work proportionally to thread pool
- High overhead for this uniformly distributed matrix

## Performance Analysis

### Memory Bandwidth

- **Theoretical Max**: ~200 GB/s (M3 Pro unified memory)
- **Achieved**: 71.2 GB/s (35.6% efficiency)
- **Bottleneck**: Memory-bound operation, not compute-bound

### Parallelism Efficiency

- **Ideal 12-core speedup**: 12×
- **Achieved**: 3.1× (25.8% parallel efficiency)
- **Reasons for limited scaling**:
  - Memory bandwidth saturation
  - Cache contention
  - Relatively small problem size for 12 cores

### Synchronization Overhead

Comparison of synchronization mechanisms:
- **No synchronization** (Rayon collect): BEST
- **Atomic operations**: +188% overhead
- **Mutex locks** (ThreadPool): +142% overhead
- **Work analysis** (Dynamic LB): +380% overhead

## Dependencies

```toml
rand = "0.8"           # Random vector generation
rayon = "1.11.0"       # Data parallelism
sprs = "0.11.4"        # Sparse matrix library
crossbeam = "0.8"      # Advanced concurrency primitives
parking_lot = "0.12"   # Faster mutex implementation
tokio = "1"            # Async runtime (for future extensions)
futures = "0.3"        # Futures and streams
num_cpus = "1.16"      # CPU core detection
```

## Matrix Information

- **File**: mc2depi.mtx (Matrix Market format)
- **Dimensions**: 525,825 × 525,825
- **Non-zeros**: 2,100,225 (0.0076% density)
- **Avg non-zeros per row**: ~4

## Project Structure

```
rust_spmv_advanced/
├── src/
│   └── main.rs              # All implementations and benchmarks
├── paper/
│   ├── analysis.tex         # LaTeX paper
│   └── analysis.pdf         # Compiled PDF
├── Cargo.toml               # Project dependencies
├── mc2depi.mtx              # Test matrix
└── README.md                # This file
```

## Lessons Learned

1. **Simple is often better**: Rayon's basic parallel iterator outperformed all custom solutions
2. **Avoid premature synchronization**: Atomics and mutexes add overhead when unnecessary
3. **Library quality matters**: Well-optimized libraries (Rayon) beat hand-rolled solutions
4. **Profile first, optimize second**: Dynamic load balancing was counterproductive
5. **Memory bandwidth is the real bottleneck**: No amount of CPU parallelism helps when memory-bound

## Comparison with Basic Implementation

Compared to the basic `rust_spmv` project:
- Basic parallel (there): 0.75ms @ 5.630 GFLOP/s
- Best here (Rayon parallel): 0.502ms @ 8.373 GFLOP/s
- **Improvement**: 1.5× faster, likely due to M3 Pro vs test system differences

## Future Improvements

1. **SIMD optimizations** - Vectorize inner loops
2. **GPU acceleration** - Use CUDA/ROCm for massive parallelism
3. **Sparse matrix formats** - Try ELL, COO, or hybrid formats
4. **Asynchronous I/O** - Stream large matrices from disk
5. **Distributed computing** - MPI-based multi-node SpMV

## How to Use Different Matrices

Edit `src/main.rs` line 361:
```rust
let path = "your-matrix.mtx";
```

## Running Specific Benchmarks

The code runs all benchmarks automatically. To modify which ones run, comment out unwanted benchmarks in `main()` (src/main.rs:379-421).

## Paper

See `paper/analysis.pdf` for detailed analysis including:
- Methodology
- Theoretical background
- Performance analysis
- Comparisons and trade-offs
- Conclusions and recommendations
