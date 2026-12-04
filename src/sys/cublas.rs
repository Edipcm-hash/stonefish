// src/sys/cublas.rs
// The subset of cuBLAS we need (SGEMM + strided-batched).

#![allow(non_camel_case_types, dead_code)]

use super::{LazyFn, CUBLAS_MODULES};
use std::ffi::c_void;

pub type cublasHandle_t = *mut c_void;
pub type cublasStatus_t = i32;
pub type cublasOperation_t = i32;

pub const CUBLAS_STATUS_SUCCESS: cublasStatus_t = 0;
pub const CUBLAS_OP_N: cublasOperation_t = 0;
pub const CUBLAS_OP_T: cublasOperation_t = 1;

/// `cublasMath_t` values. TF32 lets SGEMM run on the tensor cores with a 10-bit
/// mantissa; it is opt-in because it changes the numerics (see `gpu::set_tf32`).
pub type cublasMath_t = i32;
pub const CUBLAS_DEFAULT_MATH: cublasMath_t = 0;
pub const CUBLAS_TF32_TENSOR_OP_MATH: cublasMath_t = 3;

macro_rules! blas_fn {
    ($name:ident, $ty:ty) => {
        pub fn $name() -> Option<$ty> {
            static F: LazyFn<$ty> = LazyFn::new(CUBLAS_MODULES, stringify!($name));
            F.get()
        }
    };
}

blas_fn!(
    cublasCreate_v2,
    unsafe extern "system" fn(*mut cublasHandle_t) -> cublasStatus_t
);
blas_fn!(
    cublasDestroy_v2,
    unsafe extern "system" fn(cublasHandle_t) -> cublasStatus_t
);
blas_fn!(
    cublasSetStream_v2,
    unsafe extern "system" fn(cublasHandle_t, *mut c_void) -> cublasStatus_t
);
blas_fn!(
    cublasSetMathMode,
    unsafe extern "system" fn(cublasHandle_t, cublasMath_t) -> cublasStatus_t
);
/// `cudaDataType` / `cublasComputeType_t` values used by the TF32 path.
pub type cudaDataType = i32;
pub type cublasComputeType_t = i32;
pub const CUDA_R_32F: cudaDataType = 0;
pub const CUBLAS_COMPUTE_32F_FAST_TF32: cublasComputeType_t = 77;
pub const CUBLAS_GEMM_DEFAULT: i32 = -1;

blas_fn!(
    cublasGemmEx,
    unsafe extern "system" fn(
        cublasHandle_t,
        cublasOperation_t,
        cublasOperation_t,
        i32,
        i32,
        i32,
        *const c_void,
        *const c_void,
        cudaDataType,
        i32,
        *const c_void,
        cudaDataType,
        i32,
        *const c_void,
        *mut c_void,
        cudaDataType,
        i32,
        cublasComputeType_t,
        i32,
    ) -> cublasStatus_t
);
blas_fn!(
    cublasGemmStridedBatchedEx,
    unsafe extern "system" fn(
        cublasHandle_t,
        cublasOperation_t,
        cublasOperation_t,
        i32,
        i32,
        i32,
        *const c_void,
        *const c_void,
        cudaDataType,
        i32,
        i64,
        *const c_void,
        cudaDataType,
        i32,
        i64,
        *const c_void,
        *mut c_void,
        cudaDataType,
        i32,
        i64,
        i32,
        cublasComputeType_t,
        i32,
    ) -> cublasStatus_t
);
blas_fn!(
    cublasSgemm_v2,
    unsafe extern "system" fn(
        cublasHandle_t,
        cublasOperation_t,
        cublasOperation_t,
        i32,
        i32,
        i32,
        *const f32,
        *const f32,
        i32,
        *const f32,
        i32,
        *const f32,
        *mut f32,
        i32,
    ) -> cublasStatus_t
);
blas_fn!(
    cublasSgemmStridedBatched,
    unsafe extern "system" fn(
        cublasHandle_t,
        cublasOperation_t,
        cublasOperation_t,
        i32,
        i32,
        i32,
        *const f32,
        *const f32,
        i32,
        i64,
        *const f32,
        i32,
        i64,
        *const f32,
        *mut f32,
        i32,
        i64,
        i32,
    ) -> cublasStatus_t
);

pub fn check(res: cublasStatus_t, what: &str) {
    if res != CUBLAS_STATUS_SUCCESS {
        panic!("cuBLAS error ({what}): code {res}");
    }
}
