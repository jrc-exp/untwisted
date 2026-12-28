//! CUDA FlipDet screener (`k=2`, `k=3`, `k=5` Schur-complement kernels) compiled via NVRTC.

use anyhow::{Result, ensure};
use cudarc::{
    driver::{self, CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg, ValidAsZeroBits, DeviceRepr},
    nvrtc::{self, CompileOptions, Ptx},
};
use std::{
    collections::hash_map::DefaultHasher,
    hash::{Hash, Hasher},
    path::Path,
    sync::Arc,
    time::Instant,
};
use untwisted_core::goeritz::GoeritzTable;

const SOURCE: &str = include_str!("../kernels/flipdet.cu");

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GpuGoeritz {
    pub m: u32,
    pub n_pos: u32,
    pub allowed_p_mask: u32,
    pub inv_det: u32,
    pub x: [u32; 64],
    pub eta: [i32; 64],
    pub m_mat: [u32; 64 * 64],
}

unsafe impl DeviceRepr for GpuGoeritz {}
unsafe impl ValidAsZeroBits for GpuGoeritz {}

impl GpuGoeritz {
    pub fn from_table(t: &GoeritzTable) -> Self {
        Self::from_table_pruned(t, 0xFF)
    }

    pub fn from_table_pruned(t: &GoeritzTable, allowed_p_mask: u8) -> Self {
        let mut eta = [0i32; 64];
        for i in 0..64 {
            eta[i] = t.eta[i] as i32;
        }
        let mut x = [0u32; 64];
        x.copy_from_slice(&t.x[..64]);
        Self {
            m: t.m as u32,
            n_pos: t.n_pos as u32,
            allowed_p_mask: allowed_p_mask as u32,
            inv_det: t.inv_det_g,
            x,
            eta,
            m_mat: t.to_full_stride_m(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct GpuHit {
    pub diag_idx: u32,
    pub packed_indices: u32,
}

unsafe impl DeviceRepr for GpuHit {}
unsafe impl ValidAsZeroBits for GpuHit {}

pub struct BlackwellScreener {
    pub arch: String,
    pub cubin_bytes: Vec<u8>,
    pub nvrtc_version: String,
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    fn_k2: CudaFunction,
    fn_k3: CudaFunction,
    fn_k5: CudaFunction,
}

impl BlackwellScreener {
    /// Compile native CUDA PTX for the active device via NVRTC (with disk cache) and load module.
    pub fn new(cache_dir: &Path) -> Result<Self> {
        ensure!(
            unsafe { driver::sys::is_culib_present() },
            "CUDA driver unavailable"
        );
        let ctx = CudaContext::new(0)?;
        let stream = ctx.default_stream();
        let (major, minor) = ctx.compute_capability()?;
        let arch = format!("sm_{major}{minor}");
        let mut h = DefaultHasher::new();
        SOURCE.hash(&mut h);
        arch.hash(&mut h);
        let cache_file = cache_dir.join(format!("flipdet_{arch}_{:016x}.ptx", h.finish()));
        let ptx_src = if let Ok(cached) = std::fs::read_to_string(&cache_file) {
            cached
        } else {
            let opts = CompileOptions {
                options: vec![
                    format!("--gpu-architecture=compute_{major}{minor}"),
                    "--use_fast_math".to_string(),
                ],
                ..Default::default()
            };
            let ptx = nvrtc::compile_ptx_with_opts(SOURCE, opts)?;
            let src = ptx.to_src();
            let _ = std::fs::create_dir_all(cache_dir);
            let _ = std::fs::write(&cache_file, &src);
            src
        };
        let cubin_bytes = ptx_src.as_bytes().to_vec();
        let module = ctx.load_module(Ptx::from_src(ptx_src))?;
        let fn_k2 = module.load_function("screen_k2_batch")?;
        let fn_k3 = module.load_function("screen_k3_batch")?;
        let fn_k5 = module.load_function("screen_k5_schur")?;
        Ok(Self {
            arch,
            cubin_bytes,
            nvrtc_version: format!("nvrtc-ptx-compute_{major}{minor}"),
            ctx,
            stream,
            fn_k2,
            fn_k3,
            fn_k5,
        })
    }

    /// Screen a batch of Goeritz tables for `k=2` on Blackwell RTX 5070 Ti.
    /// Returns `(hits, device_ms)`.
    pub fn screen_k2_batch(&self, batch: &[GpuGoeritz], max_hits: u32) -> Result<(Vec<GpuHit>, f64)> {
        let n = batch.len() as u32;
        if n == 0 {
            return Ok((Vec::new(), 0.0));
        }
        let d_batch = self.stream.clone_htod(batch)?;
        let mut d_hits = self.stream.alloc_zeros::<GpuHit>(max_hits as usize)?;
        let mut d_count = self.stream.alloc_zeros::<u32>(1)?;

        let cfg = LaunchConfig {
            grid_dim: (n, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        self.stream.synchronize()?;
        let t0 = Instant::now();
        unsafe {
            let mut b = self.stream.launch_builder(&self.fn_k2);
            b.arg(&d_batch)
                .arg(&n)
                .arg(&mut d_hits)
                .arg(&mut d_count)
                .arg(&max_hits);
            b.launch(cfg)?;
        }
        self.stream.synchronize()?;
        let ms = t0.elapsed().as_secs_f64() * 1e3;

        let count_v = self.stream.clone_dtoh(&d_count)?;
        let cnt = count_v[0].min(max_hits) as usize;
        let all_hits = self.stream.clone_dtoh(&d_hits)?;
        Ok((all_hits[..cnt].to_vec(), ms))
    }

    /// Screen a batch of Goeritz tables for `k=3` on Blackwell RTX 5070 Ti.
    pub fn screen_k3_batch(&self, batch: &[GpuGoeritz], max_hits: u32) -> Result<(Vec<GpuHit>, f64)> {
        let n = batch.len() as u32;
        if n == 0 {
            return Ok((Vec::new(), 0.0));
        }
        let d_batch = self.stream.clone_htod(batch)?;
        let mut d_hits = self.stream.alloc_zeros::<GpuHit>(max_hits as usize)?;
        let mut d_count = self.stream.alloc_zeros::<u32>(1)?;

        let cfg = LaunchConfig {
            grid_dim: (n, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        self.stream.synchronize()?;
        let t0 = Instant::now();
        unsafe {
            let mut b = self.stream.launch_builder(&self.fn_k3);
            b.arg(&d_batch)
                .arg(&n)
                .arg(&mut d_hits)
                .arg(&mut d_count)
                .arg(&max_hits);
            b.launch(cfg)?;
        }
        self.stream.synchronize()?;
        let ms = t0.elapsed().as_secs_f64() * 1e3;

        let count_v = self.stream.clone_dtoh(&d_count)?;
        let cnt = count_v[0].min(max_hits) as usize;
        let all_hits = self.stream.clone_dtoh(&d_hits)?;
        Ok((all_hits[..cnt].to_vec(), ms))
    }

    /// Screen a batch of Goeritz tables for `k=5` (Schur complement) on Blackwell RTX 5070 Ti.
    pub fn screen_k5_batch(&self, batch: &[GpuGoeritz], max_hits: u32) -> Result<(Vec<GpuHit>, f64)> {
        let n = batch.len() as u32;
        if n == 0 {
            return Ok((Vec::new(), 0.0));
        }
        let max_m = batch.iter().map(|g| g.m).max().unwrap_or(0);
        if max_m < 5 {
            return Ok((Vec::new(), 0.0));
        }
        let max_triples = (max_m * (max_m - 1) * (max_m - 2)) / 6;
        let blocks_x = max_triples.div_ceil(256).max(1);

        let d_batch = self.stream.clone_htod(batch)?;
        let mut d_hits = self.stream.alloc_zeros::<GpuHit>(max_hits as usize)?;
        let mut d_count = self.stream.alloc_zeros::<u32>(1)?;

        let cfg = LaunchConfig {
            grid_dim: (blocks_x, n, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        self.stream.synchronize()?;
        let t0 = Instant::now();
        unsafe {
            let mut b = self.stream.launch_builder(&self.fn_k5);
            b.arg(&d_batch)
                .arg(&n)
                .arg(&mut d_hits)
                .arg(&mut d_count)
                .arg(&max_hits);
            b.launch(cfg)?;
        }
        self.stream.synchronize()?;
        let ms = t0.elapsed().as_secs_f64() * 1e3;

        let count_v = self.stream.clone_dtoh(&d_count)?;
        let cnt = count_v[0].min(max_hits) as usize;
        let all_hits = self.stream.clone_dtoh(&d_hits)?;
        let _ = &self.ctx;
        Ok((all_hits[..cnt].to_vec(), ms))
    }
}
