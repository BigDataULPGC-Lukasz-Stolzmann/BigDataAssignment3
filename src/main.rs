use crossbeam::channel::{bounded, Sender};
use crossbeam::thread;
use parking_lot::Mutex;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use sprs::io::read_matrix_market;
use sprs::CsMat;
use sprs::TriMat;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

fn spmv_serial(A: &CsMat<f64>, x: &[f64]) -> Vec<f64> {
    let nrows = A.rows();
    let mut y = vec![0.0f64; nrows];

    for i in 0..nrows {
        let mut sum = 0.0;
        if let Some(row) = A.outer_view(i) {
            for (col, val) in row.iter() {
                sum += val * x[col];
            }
        }
        y[i] = sum;
    }
    y
}

fn spmv_rayon_basic(A: &CsMat<f64>, x: &[f64]) -> Vec<f64> {
    let nrows = A.rows();

    (0..nrows)
        .into_par_iter()
        .map(|i| {
            let mut sum = 0.0;
            if let Some(row) = A.outer_view(i) {
                for (col, val) in row.iter() {
                    sum += val * x[col];
                }
            }
            sum
        })
        .collect()
}

fn spmv_block_parallel(A: &CsMat<f64>, x: &[f64], block_size: usize) -> Vec<f64> {
    let nrows = A.rows();
    let mut y = vec![0.0f64; nrows];

    y.par_chunks_mut(block_size)
        .enumerate()
        .for_each(|(block_idx, y_chunk)| {
            let start_row = block_idx * block_size;
            let end_row = (start_row + y_chunk.len()).min(nrows);

            for (local_i, i) in (start_row..end_row).enumerate() {
                let mut sum = 0.0;
                if let Some(row) = A.outer_view(i) {
                    for (col, val) in row.iter() {
                        sum += val * x[col];
                    }
                }
                y_chunk[local_i] = sum;
            }
        });

    y
}

fn spmv_atomic_optimized(A: &CsMat<f64>, x: &[f64]) -> Vec<f64> {
    let nrows = A.rows();
    let y = vec![0.0f64; nrows];
    let y_atomic: Vec<AtomicUsize> = y
        .iter()
        .map(|&v| AtomicUsize::new(v.to_bits() as usize))
        .collect();

    let y_atomic_ref = &y_atomic;

    (0..nrows).into_par_iter().for_each(|i| {
        let mut sum = 0.0;
        if let Some(row) = A.outer_view(i) {
            for (col, val) in row.iter() {
                sum += val * x[col];
            }
        }
        y_atomic_ref[i].store(sum.to_bits() as usize, Ordering::Relaxed);
    });

    y_atomic
        .iter()
        .map(|v| f64::from_bits(v.load(Ordering::Relaxed) as u64))
        .collect()
}

fn spmv_streaming_chunks(A: &CsMat<f64>, x: &[f64], chunk_size: usize) -> Vec<f64> {
    let nrows = A.rows();
    let mut y = vec![0.0f64; nrows];

    y.par_chunks_mut(chunk_size)
        .enumerate()
        .for_each(|(chunk_idx, y_chunk)| {
            let start_row = chunk_idx * chunk_size;

            for (local_idx, result) in y_chunk.iter_mut().enumerate() {
                let row_idx = start_row + local_idx;
                if row_idx >= nrows {
                    break;
                }

                let mut sum = 0.0;
                if let Some(row) = A.outer_view(row_idx) {
                    for (col, val) in row.iter() {
                        sum += val * x[col];
                    }
                }
                *result = sum;
            }
        });

    y
}

struct ThreadPool {
    workers: Vec<std::thread::JoinHandle<()>>,
    sender: Option<Sender<Task>>,
}

type Task = Box<dyn FnOnce() + Send + 'static>;

impl ThreadPool {
    fn new(size: usize) -> ThreadPool {
        let (sender, receiver) = bounded::<Task>(size * 2);
        let receiver = Arc::new(Mutex::new(receiver));

        let mut workers = Vec::with_capacity(size);

        for _ in 0..size {
            let receiver = Arc::clone(&receiver);

            let handle = std::thread::spawn(move || loop {
                let task = {
                    let receiver = receiver.lock();
                    receiver.recv()
                };

                match task {
                    Ok(task) => task(),
                    Err(_) => break,
                }
            });

            workers.push(handle);
        }

        ThreadPool {
            workers,
            sender: Some(sender),
        }
    }

    fn execute<F>(&self, f: F)
    where
        F: FnOnce() + Send + 'static,
    {
        let task = Box::new(f);
        self.sender.as_ref().unwrap().send(task).unwrap();
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        drop(self.sender.take());

        for _worker in &mut self.workers {}
    }
}

fn spmv_custom_threadpool(A: &CsMat<f64>, x: &[f64], num_threads: usize) -> Vec<f64> {
    let nrows = A.rows();
    let y = Arc::new(Mutex::new(vec![0.0f64; nrows]));

    thread::scope(|s| {
        let chunk_size = (nrows + num_threads - 1) / num_threads;

        for thread_id in 0..num_threads {
            let y_clone = Arc::clone(&y);
            let start = thread_id * chunk_size;
            let end = ((thread_id + 1) * chunk_size).min(nrows);

            s.spawn(move |_| {
                let mut local_results = Vec::new();

                for i in start..end {
                    let mut sum = 0.0;
                    if let Some(row) = A.outer_view(i) {
                        for (col, val) in row.iter() {
                            sum += val * x[col];
                        }
                    }
                    local_results.push((i, sum));
                }

                // Write back results
                let mut y_locked = y_clone.lock();
                for (idx, val) in local_results {
                    y_locked[idx] = val;
                }
            });
        }
    })
    .unwrap();

    Arc::try_unwrap(y).unwrap().into_inner()
}

fn spmv_hybrid_dynamic(A: &CsMat<f64>, x: &[f64]) -> Vec<f64> {
    let nrows = A.rows();

    let row_work: Vec<usize> = (0..nrows)
        .map(|i| A.outer_view(i).map(|row| row.nnz()).unwrap_or(0))
        .collect();

    let total_work: usize = row_work.iter().sum();
    let num_threads = rayon::current_num_threads();
    let work_per_thread = total_work / num_threads;

    let mut chunks = Vec::new();
    let mut current_chunk = Vec::new();
    let mut current_work = 0;

    for (row_idx, &work) in row_work.iter().enumerate() {
        current_chunk.push(row_idx);
        current_work += work;

        if current_work >= work_per_thread {
            chunks.push(std::mem::take(&mut current_chunk));
            current_work = 0;
        }
    }

    if !current_chunk.is_empty() {
        chunks.push(current_chunk);
    }

    let results: Vec<Vec<(usize, f64)>> = chunks
        .into_par_iter()
        .map(|row_indices| {
            row_indices
                .into_iter()
                .map(|i| {
                    let mut sum = 0.0;
                    if let Some(row) = A.outer_view(i) {
                        for (col, val) in row.iter() {
                            sum += val * x[col];
                        }
                    }
                    (i, sum)
                })
                .collect()
        })
        .collect();

    let mut y = vec![0.0f64; nrows];
    for chunk_results in results {
        for (idx, val) in chunk_results {
            y[idx] = val;
        }
    }

    y
}

fn benchmark<F>(name: &str, A: &CsMat<f64>, x: &[f64], f: F)
where
    F: Fn(&CsMat<f64>, &[f64]) -> Vec<f64>,
{
    println!("\n[INFO] Benchmark: {name}");

    let _ = f(A, x);

    let start = Instant::now();
    let _y = f(A, x);
    let dt = start.elapsed().as_secs_f64();

    let nnz = A.nnz() as f64;
    let gflops = (2.0 * nnz) / (dt * 1.0e9);

    let n = A.rows() as f64;
    let bytes_values = 8.0 * nnz;
    let bytes_indices = 4.0 * nnz;
    let bytes_indptr = 4.0 * (A.indptr().len() as f64);
    let bytes_x = 8.0 * n;
    let bytes_y = 8.0 * n;

    let total_bytes = bytes_values + bytes_indices + bytes_indptr + bytes_x + bytes_y;
    let bandwidth_gb_s = total_bytes / (dt * 1.0e9);

    println!("{name}:");
    println!("  Time:      {:.6} s", dt);
    println!("  Time:      {:.3} ms", dt * 1000.0);
    println!("  GFLOP/s:   {:.3}", gflops);
    println!("  BW:        {:.3} GB/s", bandwidth_gb_s);
}

fn main() {
    let path = "./mc2depi.mtx";

    println!("=======================================================");
    println!("Advanced SpMV Parallelism & Synchronization Benchmark");
    println!("=======================================================");

    println!("\n[INFO] Loading matrix from {path} ...");
    let tri_mat: TriMat<i32> = read_matrix_market(path).expect("Failed to load Matrix Market file");
    let A = tri_mat.to_csr().map(|&x| x as f64);

    println!(
        "[INFO] Matrix: {} x {} (nnz = {})",
        A.rows(),
        A.cols(),
        A.nnz()
    );
    println!("[INFO] System: {} CPU cores", num_cpus::get());
    println!("[INFO] Rayon threads: {}", rayon::current_num_threads());

    let mut rng = StdRng::seed_from_u64(42);
    let x: Vec<f64> = (0..A.cols()).map(|_| rng.r#gen::<f64>()).collect();

    println!("\n=======================================================");
    println!("BASELINE IMPLEMENTATIONS");
    println!("=======================================================");

    benchmark("1. Serial (baseline)", &A, &x, spmv_serial);
    benchmark("2. Rayon Basic Parallel", &A, &x, spmv_rayon_basic);

    println!("\n=======================================================");
    println!("ADVANCED OPTIMIZATIONS");
    println!("=======================================================");

    for block_size in [256, 512, 1024, 2048] {
        benchmark(
            &format!("3. Block Parallel (block_size={})", block_size),
            &A,
            &x,
            |a, x| spmv_block_parallel(a, x, block_size),
        );
    }

    benchmark("4. Atomic-based Optimized", &A, &x, spmv_atomic_optimized);

    for chunk_size in [128, 256, 512, 1024] {
        benchmark(
            &format!("5. Streaming Chunks (chunk_size={})", chunk_size),
            &A,
            &x,
            |a, x| spmv_streaming_chunks(a, x, chunk_size),
        );
    }

    let num_cpus = num_cpus::get();
    benchmark(
        &format!("6. Custom ThreadPool (threads={})", num_cpus),
        &A,
        &x,
        |a, x| spmv_custom_threadpool(a, x, num_cpus),
    );

    benchmark(
        "7. Hybrid Dynamic Load Balance",
        &A,
        &x,
        spmv_hybrid_dynamic,
    );

    println!("\n=======================================================");
    println!("Benchmark Complete!");
    println!("=======================================================");
}
