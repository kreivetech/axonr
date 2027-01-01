//! Cross-platform hardware profiler for CPU cores, system RAM, discrete GPUs,
//! and integrated GPUs (iGPUs) with Unified Memory Architecture (UMA).
//!
//! Adapted from Kreive Tech's `infercraft` hardware calibration layer with zero
//! external dependencies.

use std::process::Command;
use std::thread;

/// Classification of a detected GPU device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuKind {
    /// Dedicated GPU with independent VRAM (e.g., NVIDIA, AMD discrete).
    Discrete,
    /// Integrated GPU sharing host RAM via Unified Memory Architecture (Intel, AMD, Apple).
    Integrated,
}

/// Calibrated runtime execution environment separating dedicated VRAM GPUs,
/// cooperative CPU + integrated UMA GPUs, and pure host CPU systems.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExecutionEnvironment {
    /// Dedicated GPU with independent VRAM (maximizes VRAM residency and avoids PCIe ping-pong).
    DiscreteGpu,
    /// Host CPU paired with an integrated GPU sharing system RAM (UMA): large parallel batches
    /// dispatch to the iGPU while low-latency micro-steps run on multi-threaded host CPU.
    CpuAndIgpu,
    /// Multi-threaded host CPU execution with zero GPU overhead.
    CpuOnly,
}

/// Minimum scalar multiply-add work (`count * rows * cols`) before dispatching an operation
/// to an integrated GPU in [`ExecutionEnvironment::CpuAndIgpu`], avoiding `map_async` overhead
/// on tiny vectors that complete faster in CPU L1/L2 cache on shared RAM.
pub const IGPU_DISPATCH_MIN_OPS: usize = 32_768;

/// Classifies the host [`ExecutionEnvironment`] from probed [`GpuInfo`].
pub const fn classify_environment(gpu: &GpuInfo) -> ExecutionEnvironment {
    if !gpu.detected || !gpu.use_gpu {
        return ExecutionEnvironment::CpuOnly;
    }
    match gpu.kind {
        Some(GpuKind::Discrete) => ExecutionEnvironment::DiscreteGpu,
        Some(GpuKind::Integrated) => ExecutionEnvironment::CpuAndIgpu,
        None => {
            if gpu.is_integrated {
                ExecutionEnvironment::CpuAndIgpu
            } else {
                ExecutionEnvironment::DiscreteGpu
            }
        }
    }
}

/// Detected GPU/iGPU capabilities and estimated memory budget.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuInfo {
    /// Whether a compatible discrete or integrated GPU was detected.
    pub detected: bool,
    /// Optional human-readable hardware name.
    pub name: Option<String>,
    /// Classification (`Discrete` or `Integrated`).
    pub kind: Option<GpuKind>,
    /// `true` when the GPU shares unified host RAM.
    pub is_integrated: bool,
    /// Estimated total VRAM or UMA budget in megabytes.
    pub vram_total_mb: Option<u32>,
    /// Estimated available VRAM or conservative UMA budget in megabytes.
    pub vram_free_mb: Option<u32>,
    /// Whether GPU/iGPU execution is recommended for `axonr` workloads.
    pub use_gpu: bool,
}

/// Complete host hardware profile for automatic environment separation and calibration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardwareInfo {
    /// Selected execution environment (`DiscreteGpu`, `CpuAndIgpu`, or `CpuOnly`).
    pub environment: ExecutionEnvironment,
    /// Detected GPU/iGPU details.
    pub gpu: GpuInfo,
    /// Available logical CPU cores.
    pub cpu_cores: usize,
    /// Total system RAM in megabytes.
    pub ram_total_mb: u64,
    /// Recommended safe worker thread cap for [`crate::backend::CpuBackend`].
    pub recommended_threads: usize,
}

/// Zero-dependency hardware detector for CPU, RAM, and discrete/integrated GPUs.
#[derive(Debug, Default, Clone, Copy)]
pub struct HardwareDetector;

/// Computes a dynamic cache entry budget from host RAM, reserving at least 1024 MiB
/// free for the OS and allocating 25% of the remaining RAM to the caller's cache.
pub fn dynamic_cache_entry_budget(bytes_per_entry: usize) -> usize {
    let ram_mb = HardwareDetector::new().detect_system().ram_total_mb;
    let entry_bytes = bytes_per_entry.max(64) as u64;
    let usable_mb = ram_mb.saturating_sub(1024).max(64);
    let budget_bytes = (usable_mb * 1024 * 1024) / 4;
    (budget_bytes / entry_bytes).max(1) as usize
}

impl HardwareDetector {
    /// Creates a new [`HardwareDetector`].
    pub const fn new() -> Self {
        Self
    }

    /// Probes host CPU cores, RAM, and GPU/iGPU capabilities.
    pub fn detect_system(&self) -> HardwareInfo {
        let ram_total_mb = self.detect_ram_mb();
        let gpu = self.detect_gpu_with_ram(ram_total_mb);
        let cpu_cores = thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(2);
        let user_threads = std::env::var("AXONR_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok());
        let recommended_threads = resolve_thread_count(cpu_cores, user_threads);
        let environment = classify_environment(&gpu);

        HardwareInfo {
            environment,
            gpu,
            cpu_cores,
            ram_total_mb,
            recommended_threads,
        }
    }

    /// Detects discrete NVIDIA GPUs or integrated Intel/AMD/Apple GPUs.
    pub fn detect_gpu(&self) -> GpuInfo {
        let ram_total_mb = self.detect_ram_mb();
        self.detect_gpu_with_ram(ram_total_mb)
    }

    fn detect_gpu_with_ram(&self, ram_total_mb: u64) -> GpuInfo {
        if let Some(discrete) = detect_nvidia_gpu() {
            return discrete;
        }
        if let Some(igpu) = self.detect_integrated_gpu(ram_total_mb) {
            return igpu;
        }

        GpuInfo {
            detected: false,
            name: None,
            kind: None,
            is_integrated: false,
            vram_total_mb: None,
            vram_free_mb: None,
            use_gpu: false,
        }
    }

    /// Detects integrated GPUs (Intel UHD/Iris/Arc, AMD Radeon/Vega, Apple Silicon)
    /// and estimates conservative Unified Memory budgets.
    pub fn detect_integrated_gpu(&self, ram_total_mb: u64) -> Option<GpuInfo> {
        let name = probe_igpu_name()?;
        let vram_total_mb = ((ram_total_mb as f64) * 0.50) as u32;
        let vram_free_mb = ((ram_total_mb as f64) * 0.35) as u32;
        let use_gpu = ram_total_mb >= 3500;

        Some(GpuInfo {
            detected: true,
            name: Some(name),
            kind: Some(GpuKind::Integrated),
            is_integrated: true,
            vram_total_mb: Some(vram_total_mb),
            vram_free_mb: Some(vram_free_mb),
            use_gpu,
        })
    }

    /// Detects total physical host RAM in megabytes across Linux, macOS, and Windows.
    pub fn detect_ram_mb(&self) -> u64 {
        match std::env::consts::OS {
            "linux" => detect_ram_linux().unwrap_or(8192),
            "macos" => detect_ram_macos().unwrap_or(8192),
            "windows" => detect_ram_windows().unwrap_or(8192),
            _ => 8192,
        }
    }
}

/// Resolves the worker thread count from `available_threads` and an optional user override.
///
/// Defaults to `available_threads - 1` (clamped to at least `1`). When `user_threads` is
/// provided, uses the requested value clamped to `[1, available_threads.max(1)]`.
pub fn resolve_thread_count(available_threads: usize, user_threads: Option<usize>) -> usize {
    let available = available_threads.max(1);
    match user_threads {
        Some(n) => n.clamp(1, available),
        None => available.saturating_sub(1).max(1),
    }
}

fn detect_nvidia_gpu() -> Option<GpuInfo> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let line = stdout.lines().next()?.trim();
    if line.is_empty() {
        return None;
    }

    let parts: Vec<&str> = line.split(',').map(str::trim).collect();
    if parts.len() < 3 {
        return None;
    }

    let name = parts[0].to_string();
    let total = parts[1].parse::<u32>().ok()?;
    let free = parts[2].parse::<u32>().ok()?;

    Some(GpuInfo {
        detected: true,
        name: Some(name),
        kind: Some(GpuKind::Discrete),
        is_integrated: false,
        vram_total_mb: Some(total),
        vram_free_mb: Some(free),
        use_gpu: free >= 512,
    })
}

fn probe_igpu_name() -> Option<String> {
    match std::env::consts::OS {
        "linux" => probe_linux_igpu(),
        "windows" => probe_windows_igpu(),
        "macos" => probe_macos_igpu(),
        _ => None,
    }
}

fn probe_linux_igpu() -> Option<String> {
    if let Ok(output) = Command::new("lspci").output()
        && output.status.success()
    {
        let stdout = String::from_utf8_lossy(&output.stdout);
        for raw_line in stdout.lines() {
            let line = raw_line.trim();
            let lower = line.to_lowercase();
            let is_display =
                lower.contains("vga") || lower.contains("3d") || lower.contains("display");
            let is_igpu_vendor =
                lower.contains("intel") || lower.contains("amd") || lower.contains("radeon");
            if is_display && is_igpu_vendor {
                return Some(clean_lspci_name(line));
            }
        }
    }

    let entries = std::fs::read_dir("/sys/class/drm").ok()?;
    for entry in entries.flatten() {
        let fname = entry.file_name().to_string_lossy().to_string();
        if !fname.starts_with("card") || fname.contains('-') {
            continue;
        }
        let vendor_path = entry.path().join("device/vendor");
        if let Ok(vendor_hex) = std::fs::read_to_string(vendor_path) {
            match vendor_hex.trim().to_lowercase().as_str() {
                "0x8086" => return Some("Intel Integrated Graphics".to_string()),
                "0x1002" => return Some("AMD Radeon Integrated Graphics".to_string()),
                _ => {}
            }
        }
    }

    None
}

fn clean_lspci_name(line: &str) -> String {
    let after_class = line
        .find(':')
        .and_then(|p1| {
            let rest = &line[p1 + 1..];
            rest.find(':').map(|p2| rest[p2 + 1..].trim())
        })
        .unwrap_or(line);

    match after_class.find("(rev") {
        Some(pos) => after_class[..pos].trim().to_string(),
        None => after_class.to_string(),
    }
}

fn probe_windows_igpu() -> Option<String> {
    let output = Command::new("wmic")
        .args(["path", "win32_VideoController", "get", "name"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    for line in stdout.lines() {
        let trimmed = line.trim();
        let lower = trimmed.to_lowercase();
        if (lower.contains("intel") || lower.contains("amd") || lower.contains("radeon"))
            && !lower.contains("name")
        {
            return Some(trimmed.to_string());
        }
    }
    None
}

fn probe_macos_igpu() -> Option<String> {
    if std::env::consts::ARCH == "aarch64" {
        return Some("Apple Silicon GPU (Unified Memory)".to_string());
    }
    let output = Command::new("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        .ok()?;
    if output.status.success() {
        let brand = String::from_utf8_lossy(&output.stdout).to_lowercase();
        if brand.contains("intel") {
            return Some("Intel Integrated Graphics (macOS)".to_string());
        }
    }
    None
}

fn detect_ram_linux() -> Option<u64> {
    let content = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in content.lines() {
        if line.starts_with("MemTotal:") {
            let mut parts = line.split_whitespace();
            let _label = parts.next()?;
            let kb = parts.next()?.parse::<u64>().ok()?;
            return Some(kb / 1024);
        }
    }
    None
}

fn detect_ram_macos() -> Option<u64> {
    let output = Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let bytes = String::from_utf8_lossy(&output.stdout)
        .trim()
        .parse::<u64>()
        .ok()?;
    Some(bytes / (1024 * 1024))
}

fn detect_ram_windows() -> Option<u64> {
    let output = Command::new("wmic")
        .args(["ComputerSystem", "get", "TotalPhysicalMemory"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    for line in stdout.lines() {
        let val = line.trim();
        if !val.is_empty() && val.chars().all(|c| c.is_ascii_digit()) {
            let bytes = val.parse::<u64>().ok()?;
            return Some(bytes / (1024 * 1024));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hardware_detector_reports_valid_host_metrics() {
        let info = HardwareDetector::new().detect_system();
        assert!(info.cpu_cores >= 1);
        assert!(info.ram_total_mb >= 512);
        assert!(info.recommended_threads >= 1);
        assert!(info.recommended_threads <= info.cpu_cores);
    }

    #[test]
    fn resolve_thread_count_defaults_to_available_minus_one_and_honors_override() {
        assert_eq!(resolve_thread_count(1, None), 1);
        assert_eq!(resolve_thread_count(2, None), 1);
        assert_eq!(resolve_thread_count(8, None), 7);
        assert_eq!(resolve_thread_count(8, Some(4)), 4);
        assert_eq!(resolve_thread_count(2, Some(2)), 2);
        assert_eq!(resolve_thread_count(4, Some(0)), 1);
        assert_eq!(resolve_thread_count(4, Some(99)), 4);
    }

    #[test]
    fn classify_environment_separates_discrete_igpu_and_cpu_only() {
        let discrete = GpuInfo {
            detected: true,
            name: Some("Tesla T4".to_string()),
            kind: Some(GpuKind::Discrete),
            is_integrated: false,
            vram_total_mb: Some(15360),
            vram_free_mb: Some(15000),
            use_gpu: true,
        };
        assert_eq!(classify_environment(&discrete), ExecutionEnvironment::DiscreteGpu);

        let igpu = GpuInfo {
            detected: true,
            name: Some("Intel Iris Xe".to_string()),
            kind: Some(GpuKind::Integrated),
            is_integrated: true,
            vram_total_mb: Some(4096),
            vram_free_mb: Some(2800),
            use_gpu: true,
        };
        assert_eq!(classify_environment(&igpu), ExecutionEnvironment::CpuAndIgpu);

        let low_ram_igpu = GpuInfo {
            use_gpu: false,
            ..igpu
        };
        assert_eq!(classify_environment(&low_ram_igpu), ExecutionEnvironment::CpuOnly);

        let none = GpuInfo {
            detected: false,
            name: None,
            kind: None,
            is_integrated: false,
            vram_total_mb: None,
            vram_free_mb: None,
            use_gpu: false,
        };
        assert_eq!(classify_environment(&none), ExecutionEnvironment::CpuOnly);
    }
}
