// src/gpu.rs
// GPU matmul through cuBLAS, NO EXTERNAL CRATE (our own FFI, src/sys).
//
// With the `cuda` feature off everything runs on the CPU; this keeps the
// project buildable and testable on machines without CUDA.
//
// The row-major <-> column-major bridge: cuBLAS is column-major, so
//   C(m,n) = A*B  =>  C^T = B^T*A^T  (the operands swap)
// expressed through transa/transb. Transposes are never materialized.

use crate::tensor::Matrix;

/// Is the GPU path available in this build?
pub const HAS_CUDA: bool = cfg!(feature = "cuda");

/// Can the GPU path actually run here?
///
/// Compile-time [`HAS_CUDA`] only says the code was built in; this asks the
/// driver, cuBLAS and NVRTC whether they load. A missing CUDA toolkit on a
/// machine with an NVIDIA driver must fall back to the CPU, not panic.
pub fn has_cuda() -> bool {
    #[cfg(feature = "cuda")]
    {
        crate::sys::dev::runtime_available()
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

#[cfg(feature = "cuda")]
mod imp {
    use super::Matrix;
    use crate::sys::cublas;
    use crate::sys::dev::{self, DevBuf, DevPtr, Function, Kargs, Module};
    use std::sync::OnceLock;

    /// Row-major GEMM modu (C = op(A)·op(B)).
    #[derive(Clone, Copy, PartialEq)]
    pub enum GemmMode {
        /// C = A·B     (A: m×k, B: k×n)
        Nn,
        /// C = A·Bᵀ    (A: m×k, B: n×k)
        Nt,
        /// C = Aᵀ·B    (A: k×m, B: k×n)
        Tn,
    }

    // ---- cuBLAS handle ----
    struct Blas(cublas::cublasHandle_t);
    unsafe impl Send for Blas {}
    unsafe impl Sync for Blas {}
    static BLAS: OnceLock<Blas> = OnceLock::new();
    /// TF32 opt-in, set by [`set_tf32`] from the training entry points.
    static TF32: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    fn blas() -> cublas::cublasHandle_t {
        BLAS.get_or_init(|| unsafe {
            let mut h: cublas::cublasHandle_t = std::ptr::null_mut();
            let create = cublas::cublasCreate_v2().unwrap_or_else(|| {
                panic!(
                    "cuBLAS is not installed: cublasCreate_v2 not found in {} \
                     (install the CUDA runtime or run with --no-default-features)",
                    "any of cublas64_13.dll / cublas64_12.dll"
                )
            });
            cublas::check(create(&mut h), "cublasCreate");
            Blas(h)
        })
        .0
    }

    /// Single (unbatched) device GEMM.
    #[allow(clippy::too_many_arguments)]
    pub fn dev_gemm<A, B, C>(
        c: &mut C,
        a: &A,
        b: &B,
        m: usize,
        n: usize,
        k: usize,
        a_row: usize,
        b_row: usize,
        c_row: usize,
        mode: GemmMode,
    ) where
        A: DevPtr,
        B: DevPtr,
        C: DevPtr,
    {
        dev_gemm_batched(c, a, b, m, n, k, a_row, b_row, c_row, 0, 0, 0, 1, 0.0, mode);
    }

    /// Accumulating single device GEMM: `C += op(A)*op(B)`.
    ///
    /// Parameter gradients MUST go through this variant: the training loop runs
    /// `accum` micro-batches between two optimizer steps and only the first one
    /// zeroes the gradients, so a `beta = 0` write would keep just the last
    /// micro-batch (that was a real bug: 15 of 16 micro-batches were discarded).
    /// Forward-only GEMMs keep using [`dev_gemm`].
    #[allow(clippy::too_many_arguments)]
    pub fn dev_gemm_acc<A, B, C>(
        c: &mut C,
        a: &A,
        b: &B,
        m: usize,
        n: usize,
        k: usize,
        a_row: usize,
        b_row: usize,
        c_row: usize,
        mode: GemmMode,
    ) where
        A: DevPtr,
        B: DevPtr,
        C: DevPtr,
    {
        dev_gemm_batched(c, a, b, m, n, k, a_row, b_row, c_row, 0, 0, 0, 1, 1.0, mode);
    }

    /// Enable or disable TF32 tensor-core math for every subsequent GEMM.
    ///
    /// f32 GEMMs on Blackwell run on the FP32 CUDA cores; TF32 feeds the same
    /// operands to the tensor cores with a 10-bit mantissa and is ~2-4x faster.
    /// The first TF32 GEMM probes the support: if the driver or the shape
    /// rejects it, the call falls back to SGEMM and TF32 stays off.
    pub fn set_tf32(enabled: bool) {
        if enabled && !super::has_cuda() {
            return;
        }
        TF32.store(enabled, std::sync::atomic::Ordering::Relaxed);
    }

    /// TF32 GEMM through `cublasGemmEx`; false means "not supported, use SGEMM".
    ///
    /// `cublasSetMathMode(CUBLAS_TF32_TENSOR_OP_MATH)` is rejected by CUDA 13
    /// (`cublasSgemm` then returns CUBLAS_STATUS_NOT_SUPPORTED), so the tensor
    /// cores are reached through the Ex entry point with an explicit compute
    /// type instead. The first rejection turns TF32 off for the process.
    #[allow(clippy::too_many_arguments)]
    unsafe fn gemm_ex<A: DevPtr, B: DevPtr, C: DevPtr>(
        h: cublas::cublasHandle_t,
        transa: cublas::cublasOperation_t,
        transb: cublas::cublasOperation_t,
        m: usize,
        n: usize,
        k: usize,
        b: &B,
        b_row: usize,
        b_bstride: usize,
        a: &A,
        a_row: usize,
        a_bstride: usize,
        beta: f32,
        c: &C,
        c_row: usize,
        c_bstride: usize,
        batch: usize,
    ) -> bool {
        use std::ffi::c_void;
        let alpha = 1.0f32;
        let ok = if batch <= 1 {
            match cublas::cublasGemmEx() {
                None => false,
                Some(f) => {
                    f(
                        h,
                        transa,
                        transb,
                        n as i32,
                        m as i32,
                        k as i32,
                        &alpha as *const f32 as *const c_void,
                        b.dptr() as usize as *const c_void,
                        cublas::CUDA_R_32F,
                        b_row as i32,
                        a.dptr() as usize as *const c_void,
                        cublas::CUDA_R_32F,
                        a_row as i32,
                        &beta as *const f32 as *const c_void,
                        c.dptr() as usize as *mut c_void,
                        cublas::CUDA_R_32F,
                        c_row as i32,
                        cublas::CUBLAS_COMPUTE_32F_FAST_TF32,
                        cublas::CUBLAS_GEMM_DEFAULT,
                    ) == cublas::CUBLAS_STATUS_SUCCESS
                }
            }
        } else {
            match cublas::cublasGemmStridedBatchedEx() {
                None => false,
                Some(f) => {
                    f(
                        h,
                        transa,
                        transb,
                        n as i32,
                        m as i32,
                        k as i32,
                        &alpha as *const f32 as *const c_void,
                        b.dptr() as usize as *const c_void,
                        cublas::CUDA_R_32F,
                        b_row as i32,
                        b_bstride as i64,
                        a.dptr() as usize as *const c_void,
                        cublas::CUDA_R_32F,
                        a_row as i32,
                        a_bstride as i64,
                        &beta as *const f32 as *const c_void,
                        c.dptr() as usize as *mut c_void,
                        cublas::CUDA_R_32F,
                        c_row as i32,
                        c_bstride as i64,
                        batch as i32,
                        cublas::CUBLAS_COMPUTE_32F_FAST_TF32,
                        cublas::CUBLAS_GEMM_DEFAULT,
                    ) == cublas::CUBLAS_STATUS_SUCCESS
                }
            }
        };
        if !ok {
            TF32.store(false, std::sync::atomic::Ordering::Relaxed);
        }
        ok
    }

    /// Strided-batched device GEMM: C_i = op(A_i)*op(B_i).
    #[allow(clippy::too_many_arguments)]
    pub fn dev_gemm_batched<A, B, C>(
        c: &mut C,
        a: &A,
        b: &B,
        m: usize,
        n: usize,
        k: usize,
        a_row: usize,
        b_row: usize,
        c_row: usize,
        a_bstride: usize,
        b_bstride: usize,
        c_bstride: usize,
        batch: usize,
        beta: f32,
        mode: GemmMode,
    ) where
        A: DevPtr,
        B: DevPtr,
        C: DevPtr,
    {
        // In the column-major world the operands swap.
        let (transa, transb) = match mode {
            GemmMode::Nn => (cublas::CUBLAS_OP_N, cublas::CUBLAS_OP_N),
            GemmMode::Nt => (cublas::CUBLAS_OP_T, cublas::CUBLAS_OP_N),
            GemmMode::Tn => (cublas::CUBLAS_OP_N, cublas::CUBLAS_OP_T),
        };
        let alpha = 1.0f32;
        let h = blas();
        let tf32 = TF32.load(std::sync::atomic::Ordering::Relaxed);

        unsafe {
            if tf32
                && gemm_ex(
                    h, transa, transb, m, n, k, b, b_row, b_bstride, a, a_row, a_bstride, beta, c,
                    c_row, c_bstride, batch,
                )
            {
                return;
            }
            if batch <= 1 {
                cublas::check(
                    cublas::cublasSgemm_v2().expect("cublasSgemm")(
                        h,
                        transa,
                        transb,
                        n as i32,
                        m as i32,
                        k as i32,
                        &alpha,
                        b.dptr() as *const f32,
                        b_row as i32,
                        a.dptr() as *const f32,
                        a_row as i32,
                        &beta,
                        c.dptr() as *mut f32,
                        c_row as i32,
                    ),
                    "cublasSgemm",
                );
            } else {
                cublas::check(
                    cublas::cublasSgemmStridedBatched().expect("cublasSgemmStridedBatched")(
                        h,
                        transa,
                        transb,
                        n as i32,
                        m as i32,
                        k as i32,
                        &alpha,
                        b.dptr() as *const f32,
                        b_row as i32,
                        b_bstride as i64,
                        a.dptr() as *const f32,
                        a_row as i32,
                        a_bstride as i64,
                        &beta,
                        c.dptr() as *mut f32,
                        c_row as i32,
                        c_bstride as i64,
                        batch as i32,
                    ),
                    "cublasSgemmStridedBatched",
                );
            }
        }
    }

    /// Multiply two CPU matrices on the GPU (simple path).
    ///
    /// Feeds the profiling counters: `matmul` measures the total time and
    /// `transfer` the H2D/D2H copies inside it. Without these hooks
    /// `test-gpt-profile` reported 0 ms for the two largest buckets.
    pub fn matmul_gpu(a: &Matrix, b: &Matrix) -> Matrix {
        if !super::has_cuda() {
            return a.matmul(b);
        }
        let t_start = crate::profile::start();
        let t_up = std::time::Instant::now();
        let mut c = DevBuf::zeros(a.rows * b.cols);
        let da = DevBuf::from_host(&a.data);
        let db = DevBuf::from_host(&b.data);
        let mut transfer_ns: u64 = t_up.elapsed().as_nanos() as u64;
        dev_gemm(
            &mut c,
            &da,
            &db,
            a.rows,
            b.cols,
            a.cols,
            a.cols,
            b.cols,
            b.cols,
            GemmMode::Nn,
        );
        let t_down = std::time::Instant::now();
        let out = c.to_host();
        transfer_ns += t_down.elapsed().as_nanos() as u64;
        if let Some(t0) = t_start {
            crate::profile::add_matmul(t0.elapsed().as_nanos() as u64, transfer_ns);
        }
        Matrix::from_vec(a.rows, b.cols, out)
    }

    /// C = A*B^T (without materializing the transpose).
    pub fn matmul_bt_gpu(a: &Matrix, b: &Matrix) -> Matrix {
        if !super::has_cuda() {
            return a.matmul(&b.transpose());
        }
        let mut c = DevBuf::zeros(a.rows * b.rows);
        let da = DevBuf::from_host(&a.data);
        let db = DevBuf::from_host(&b.data);
        dev_gemm(
            &mut c,
            &da,
            &db,
            a.rows,
            b.rows,
            a.cols,
            a.cols,
            b.cols,
            b.rows,
            GemmMode::Nt,
        );
        Matrix::from_vec(a.rows, b.rows, c.to_host())
    }

    /// C = A^T*B (without materializing the transpose).
    pub fn matmul_ta_gpu(a: &Matrix, b: &Matrix) -> Matrix {
        if !super::has_cuda() {
            return a.transpose().matmul(b);
        }
        let mut c = DevBuf::zeros(a.cols * b.cols);
        let da = DevBuf::from_host(&a.data);
        let db = DevBuf::from_host(&b.data);
        // Tn: A acts as (k x m) -> m = a.cols, n = b.cols, k = a.rows
        dev_gemm(
            &mut c,
            &da,
            &db,
            a.cols,
            b.cols,
            a.rows,
            a.cols,
            b.cols,
            b.cols,
            GemmMode::Tn,
        );
        Matrix::from_vec(a.cols, b.cols, c.to_host())
    }

    // ---- CUDA kernel module (via NVRTC, at runtime) ----

    static MODULE: OnceLock<Module> = OnceLock::new();

    fn module() -> &'static Module {
        MODULE.get_or_init(|| {
            let src = crate::gpu_kernels::SRC;
            let ptx = compile_cached(src);
            Module::from_ptx(&ptx).unwrap_or_else(|e| panic!("could not load the GPU module: {e}"))
        })
    }

    /// Fetch a kernel function (panics if missing).
    pub fn kernel(name: &str) -> Function {
        // Every launch used to re-resolve the function handle (cuModuleGetFunction
        // plus a CString allocation). A 222M step issues ~25k launches, so the
        // cache is a measurable win and costs one HashMap lookup.
        static CACHE: OnceLock<std::sync::Mutex<std::collections::HashMap<String, Function>>> =
            OnceLock::new();
        let cache = CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
        if let Some(f) = cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(name)
            .copied()
        {
            return f;
        }
        let f = module()
            .func(name)
            .unwrap_or_else(|e| panic!("could not load kernel: {name}: {e}"));
        cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(name.to_string(), f);
        f
    }

    fn compile_cached(src: &str) -> String {
        use crate::sys::nvrtc;
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let (maj, min) = dev::compute_capability();
        let arch: &'static str = match (maj, min) {
            (12, _) => "compute_120",
            (10, _) => "compute_100",
            (9, _) => "compute_90",
            (8, 9) => "compute_89",
            (8, 6) => "compute_86",
            (8, 0) => "compute_80",
            _ => "compute_90",
        };

        let mut h = DefaultHasher::new();
        src.hash(&mut h);
        arch.hash(&mut h);
        crate::VERSION.hash(&mut h);
        let key = format!("{:016x}", h.finish());

        let dir = std::path::Path::new("target").join("gpu-cache");
        let path = dir.join(format!("kernels-{key}.ptx"));
        if let Ok(s) = std::fs::read_to_string(&path) {
            return s;
        }

        let opt = format!("--gpu-architecture={arch}");
        let ptx = nvrtc::compile(src, &[&opt, "--fmad=true", "--use_fast_math"])
            .unwrap_or_else(|e| panic!("could not compile the CUDA kernels (NVRTC): {e}"));
        let _ = std::fs::create_dir_all(&dir);
        let _ = std::fs::write(&path, &ptx);
        ptx
    }

    /// 1D grid: 256 thread/blok.
    pub fn cfg_1d(n: usize) -> ((u32, u32, u32), (u32, u32, u32)) {
        let threads = 256u32;
        let blocks = ((n as u64).div_ceil(threads as u64)).max(1) as u32;
        ((blocks, 1, 1), (threads, 1, 1))
    }

    /// One block per row.
    pub fn cfg_rows(rows: usize, threads: u32) -> ((u32, u32, u32), (u32, u32, u32)) {
        ((rows as u32, 1, 1), (threads, 1, 1))
    }

    /// Kernel launch shortcut.
    pub fn launch(
        name: &str,
        grid: ((u32, u32, u32), (u32, u32, u32)),
        shared: u32,
        args: &mut Kargs,
    ) {
        dev::launch(kernel(name), grid.0, grid.1, shared, args);
    }
}

#[cfg(feature = "cuda")]
pub use imp::{
    cfg_1d, cfg_rows, dev_gemm, dev_gemm_acc, dev_gemm_batched, kernel, launch, matmul_bt_gpu,
    matmul_gpu, matmul_ta_gpu, set_tf32, GemmMode,
};

/// No-op when the crate is built without CUDA.
#[cfg(not(feature = "cuda"))]
pub fn set_tf32(_enabled: bool) {}

/// With CUDA off: the same interface, CPU path.
#[cfg(not(feature = "cuda"))]
pub fn matmul_gpu(a: &Matrix, b: &Matrix) -> Matrix {
    a.matmul(b)
}

#[cfg(not(feature = "cuda"))]
pub fn matmul_bt_gpu(a: &Matrix, b: &Matrix) -> Matrix {
    a.matmul(&b.transpose())
}

#[cfg(not(feature = "cuda"))]
pub fn matmul_ta_gpu(a: &Matrix, b: &Matrix) -> Matrix {
    a.transpose().matmul(b)
}
