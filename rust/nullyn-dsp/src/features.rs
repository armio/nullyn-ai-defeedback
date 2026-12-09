//! Causal side-chain analysis: spectral peak candidates and their 17 features.
//!
//! Runs on the microphone (or residual) every hop on a Hann window. Nothing
//! here touches the audio path; it only produces `(frequency, features)` for
//! each candidate peak, which a detector turns into notch decisions.
//! Port of `nullyn/features.py`; window and hop scale with the sample rate
//! (64 ms / 16 ms, i.e. 1,024 / 256 samples at 16 kHz).

use crate::fft::{Fft, C64};
use crate::npcompat::{hanning, pairwise_sum_by, round_half_even, std};
use crate::RESEARCH_FS;

pub const NFFT_AT_16K: usize = 1024;
pub const HOP_AT_16K: usize = 256;
/// Candidate peaks per frame.
pub const NCAND: usize = 5;
/// Frames of history (~1 s).
pub const HIST: usize = 64;
pub const FMIN: f64 = 80.0;
pub const FMAX: f64 = 7800.0;
/// Length of a candidate's feature vector.
pub const N_FEATURES: usize = 17;

pub const FEATURE_NAMES: [&str; N_FEATURES] = [
    "papr",
    "pnpr",
    "phpr",
    "subhr",
    "ipmp",
    "slope4",
    "slope8",
    "fstd",
    "amstd",
    "dur",
    "birth_flux",
    "width",
    "logf",
    "lvl_vs_avg",
    "flux",
    "n_strong",
    "lvl_rel_max",
];

const X4: [f64; 4] = [-1.5, -0.5, 0.5, 1.5];
const X8: [f64; 8] = [-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5];
const D4: f64 = 5.0;
const D8: f64 = 42.0;

/// A spectral peak that may be howl.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Candidate {
    /// FFT bin of the peak.
    pub k: usize,
    /// Interpolated frequency in Hz.
    pub f: f64,
    /// Features, in the order of [`FEATURE_NAMES`].
    pub x: [f64; N_FEATURES],
}

impl Default for Candidate {
    fn default() -> Self {
        Self {
            k: 0,
            f: 0.0,
            x: [0.0; N_FEATURES],
        }
    }
}

pub struct SideChain {
    pub fs: f64,
    pub nfft: usize,
    pub hop: usize,
    /// Spectrum bins, `nfft / 2 + 1`.
    pub nb: usize,
    pub kmin: usize,
    pub kmax: usize,
    win: Vec<f64>,
    buf: Vec<f64>,
    ring: Vec<f64>,
    w: usize,
    hist: Vec<f64>,
    pk_hist: Vec<bool>,
    fr_hist: Vec<f64>,
    flux_hist: [f64; HIST],
    run: Vec<i64>,
    birth_flux: Vec<f64>,
    avg: Vec<f64>,
    t: u64,
    pending: usize,
    // scratch
    fft: Fft,
    spec: Vec<C64>,
    p: Vec<f64>,
    near_prev: Vec<bool>,
    prev_run: Vec<i64>,
    bf: Vec<f64>,
    cands: [Candidate; NCAND],
    n_cands: usize,
}

impl SideChain {
    pub fn new(fs: f64) -> Self {
        Self::with_fmax(fs, FMAX)
    }

    pub fn with_fmax(fs: f64, fmax: f64) -> Self {
        let scale = fs / RESEARCH_FS;
        let mut nfft = round_half_even(NFFT_AT_16K as f64 * scale) as usize;
        if nfft % 2 == 1 {
            nfft += 1;
        }
        let nfft = nfft.max(32);
        let hop = (round_half_even(HOP_AT_16K as f64 * scale) as usize).max(1);
        let nb = nfft / 2 + 1;
        let kmin = ((FMIN / fs * nfft as f64) as usize).max(2);
        let kmax = ((fmax / fs * nfft as f64) as usize).min(nb - 12);
        let fft = Fft::new(nfft);
        let mut sc = Self {
            fs,
            nfft,
            hop,
            nb,
            kmin,
            kmax,
            win: hanning(nfft),
            buf: vec![0.0; nfft],
            ring: vec![0.0; nfft],
            w: 0,
            hist: vec![-120.0; HIST * nb],
            pk_hist: vec![false; HIST * nb],
            fr_hist: vec![0.0; HIST * nb],
            flux_hist: [0.0; HIST],
            run: vec![0; nb],
            birth_flux: vec![0.0; nb],
            avg: vec![-120.0; nb],
            t: 0,
            pending: 0,
            spec: vec![C64::default(); fft.bins()],
            fft,
            p: vec![0.0; nb],
            near_prev: vec![false; nb],
            prev_run: vec![0; nb],
            bf: vec![0.0; nb],
            cands: [Candidate::default(); NCAND],
            n_cands: 0,
        };
        sc.reset();
        sc
    }

    pub fn reset(&mut self) {
        self.buf.fill(0.0);
        self.ring.fill(0.0);
        self.w = 0;
        self.hist.fill(-120.0);
        self.pk_hist.fill(false);
        self.fr_hist.fill(0.0);
        self.flux_hist = [0.0; HIST];
        self.run.fill(0);
        self.birth_flux.fill(0.0);
        self.avg.fill(-120.0);
        self.t = 0;
        self.pending = 0;
        self.n_cands = 0;
    }

    /// Samples already buffered towards the next frame (always `< hop`).
    pub fn pending(&self) -> usize {
        self.pending
    }

    /// Frames analysed since the last reset.
    pub fn frames(&self) -> u64 {
        self.t
    }

    /// Candidates of the most recent frame.
    pub fn candidates(&self) -> &[Candidate] {
        &self.cands[..self.n_cands]
    }

    /// Feed samples; call `on_frame` with each completed frame's candidates.
    ///
    /// The analysis window slides through `x` at hop intervals, so one long
    /// array and a sequence of short blocks give the same frames.
    pub fn push<F: FnMut(&[Candidate])>(&mut self, x: &[f64], mut on_frame: F) {
        let mut i = 0;
        while i < x.len() {
            let until = self.hop - self.pending;
            let take = (x.len() - i).min(until);
            if self.push_partial(&x[i..i + take]) {
                on_frame(self.candidates());
            }
            i += take;
        }
    }

    /// Feed at most the samples left before the next frame boundary
    /// (`hop - pending`). Returns `true` if a frame completed; its
    /// candidates are then in [`SideChain::candidates`].
    pub fn push_partial(&mut self, x: &[f64]) -> bool {
        debug_assert!(x.len() <= self.hop - self.pending);
        self.write_ring(x);
        self.pending += x.len();
        if self.pending >= self.hop {
            self.assemble_window();
            self.analyze();
            self.pending -= self.hop;
            true
        } else {
            false
        }
    }

    fn write_ring(&mut self, src: &[f64]) {
        let n = src.len();
        if n == 0 {
            return;
        }
        let cap = self.nfft;
        if n >= cap {
            self.ring.copy_from_slice(&src[n - cap..]);
            self.w = 0;
            return;
        }
        let w = self.w;
        let end = w + n;
        if end <= cap {
            self.ring[w..end].copy_from_slice(src);
            self.w = if end == cap { 0 } else { end };
        } else {
            let k = cap - w;
            self.ring[w..].copy_from_slice(&src[..k]);
            self.ring[..n - k].copy_from_slice(&src[k..]);
            self.w = n - k;
        }
    }

    fn assemble_window(&mut self) {
        let w = self.w;
        if w == 0 {
            self.buf.copy_from_slice(&self.ring);
        } else {
            let cap = self.nfft;
            self.buf[..cap - w].copy_from_slice(&self.ring[w..]);
            self.buf[cap - w..].copy_from_slice(&self.ring[..w]);
        }
    }

    #[inline]
    fn row(&self, t: u64) -> usize {
        (t % HIST as u64) as usize
    }

    #[inline]
    fn row_back(&self, j: u64) -> usize {
        // (t - j) % HIST with Python's non-negative modulo.
        ((self.t + HIST as u64 * 8 - j) % HIST as u64) as usize
    }

    fn analyze(&mut self) {
        let nb = self.nb;
        {
            let rb = self.fft.real_buf_mut();
            for ((r, &b), &w) in rb.iter_mut().zip(self.buf.iter()).zip(self.win.iter()) {
                *r = b * w;
            }
        }
        self.fft.rfft_buf(&mut self.spec);
        for (p, c) in self.p.iter_mut().zip(self.spec.iter()) {
            let a = c.re.hypot(c.im);
            *p = 10.0 * (a * a + 1e-12).log10();
        }
        let (lo, hi) = (self.kmin, self.kmax);
        let prev_row = self.row_back(1);
        let i = self.row(self.t);
        let flux = {
            let p = &self.p;
            let prev = &self.hist[prev_row * nb..(prev_row + 1) * nb];
            pairwise_sum_by(hi - lo, |j| (p[lo + j] - prev[lo + j]).max(0.0)) / (hi - lo) as f64
        };
        self.hist[i * nb..(i + 1) * nb].copy_from_slice(&self.p);
        self.flux_hist[i] = flux;

        // Peaks: P[k] > P[k-1] and P[k] >= P[k+1] for k in [lo, hi].
        {
            let p = &self.p;
            let is_pk = &mut self.pk_hist[i * nb..(i + 1) * nb];
            is_pk.fill(false);
            for k in lo..=hi {
                is_pk[k] = p[k] > p[k - 1] && p[k] >= p[k + 1];
            }
            let d = &mut self.fr_hist[i * nb..(i + 1) * nb];
            d.fill(0.0);
            for k in lo..=hi {
                if is_pk[k] {
                    let (a, b, c) = (p[k - 1], p[k], p[k + 1]);
                    let den = a - 2.0 * b + c;
                    d[k] = if den.abs() > 1e-9 {
                        0.5 * (a - c) / den
                    } else {
                        0.0
                    };
                }
            }
        }

        // Run lengths and birth flux, with a 1-bin circular neighbourhood.
        {
            let prev_pk = &self.pk_hist[prev_row * nb..(prev_row + 1) * nb];
            for k in 0..nb {
                let l = if k == 0 { nb - 1 } else { k - 1 };
                let r = if k == nb - 1 { 0 } else { k + 1 };
                self.near_prev[k] = prev_pk[k] || prev_pk[l] || prev_pk[r];
                self.prev_run[k] = self.run[k].max(self.run[l]).max(self.run[r]);
                self.bf[k] = self.birth_flux[k]
                    .max(self.birth_flux[l])
                    .max(self.birth_flux[r]);
            }
            let is_pk = &self.pk_hist[i * nb..(i + 1) * nb];
            for k in 0..nb {
                let newrun = if is_pk[k] && self.near_prev[k] {
                    self.prev_run[k] + 1
                } else if is_pk[k] {
                    1
                } else {
                    0
                };
                let born = is_pk[k] && newrun == 1;
                let cont = is_pk[k] && !born;
                self.birth_flux[k] = if born {
                    flux
                } else if cont {
                    self.bf[k]
                } else {
                    0.0
                };
                self.run[k] = newrun;
            }
        }

        let mean_p = {
            let p = &self.p;
            10.0 * (pairwise_sum_by(hi - lo, |j| 10f64.powf(p[lo + j] / 10.0)) / (hi - lo) as f64
                + 1e-12)
                .log10()
        };
        let max_p = self.p[lo..hi]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);

        // Top NCAND peaks by level (ties: higher bin first, like the
        // reversed argsort in Python), then the >= meanP + 6 dB gate.
        let mut top = [(0usize, f64::NEG_INFINITY); NCAND];
        let mut n_top = 0;
        let mut n_strong = 0usize;
        let mut any_peak = false;
        for k in lo..=hi {
            if !self.pk_hist[i * nb + k] {
                continue;
            }
            any_peak = true;
            let v = self.p[k];
            if v > mean_p + 20.0 {
                n_strong += 1;
            }
            // Insert keeping (level desc, bin desc); later bins win ties.
            let mut pos = n_top;
            while pos > 0 && v >= top[pos - 1].1 {
                pos -= 1;
            }
            if pos < NCAND {
                let end = n_top.min(NCAND - 1);
                let mut q = end;
                while q > pos {
                    top[q] = top[q - 1];
                    q -= 1;
                }
                top[pos] = (k, v);
                n_top = (n_top + 1).min(NCAND);
            }
        }
        self.n_cands = 0;
        if any_peak {
            for &(kk, v) in &top[..n_top] {
                if v < mean_p + 6.0 {
                    continue;
                }
                let dk = self.fr_hist[i * nb + kk];
                let c = self.features(kk, dk, mean_p, max_p, flux, n_strong as f64);
                self.cands[self.n_cands] = c;
                self.n_cands += 1;
            }
        }
        if self.t == 0 {
            self.avg.copy_from_slice(&self.p);
        } else {
            for (a, &p) in self.avg.iter_mut().zip(self.p.iter()) {
                *a = 0.94 * *a + 0.06 * p;
            }
        }
        self.t += 1;
    }

    fn lv(&self, j: f64) -> f64 {
        let j = round_half_even(j) as i64;
        if j < 1 || j >= self.nb as i64 - 1 {
            return -120.0;
        }
        let j = j as usize;
        self.p[j - 1].max(self.p[j]).max(self.p[j + 1])
    }

    fn features(
        &self,
        k: usize,
        dk: f64,
        mean_p: f64,
        max_p: f64,
        flux: f64,
        n_strong: f64,
    ) -> Candidate {
        let nb = self.nb;
        let p = &self.p;
        // Neighbourhood excluding the peak and its two nearest bins on each side.
        let mut neigh = [0.0f64; 10];
        let mut nn = 0;
        let a0 = k.saturating_sub(8);
        let a1 = k.saturating_sub(3);
        for j in a0..a1 {
            neigh[nn] = p[j];
            nn += 1;
        }
        for j in (k + 4)..(k + 9).min(nb) {
            neigh[nn] = p[j];
            nn += 1;
        }
        let pnpr = p[k]
            - 10.0
                * (pairwise_sum_by(nn, |j| 10f64.powf(neigh[j] / 10.0)) / nn as f64 + 1e-12)
                    .log10();
        let kf = k as f64 + dk;
        let phpr = p[k]
            - self
                .lv(2.0 * kf)
                .max(self.lv(3.0 * kf))
                .max(self.lv(4.0 * kf));
        let subhr = p[k] - self.lv(0.5 * kf);

        // Last 8 frames, newest first.
        let lo = k.saturating_sub(1);
        let hi = k + 2;
        let mut idx = [0usize; 8];
        for (j, r) in idx.iter_mut().enumerate() {
            *r = self.row_back(j as u64);
        }
        let mut loc = [0.0f64; 8];
        for (j, &r) in idx.iter().enumerate() {
            let row = &self.hist[r * nb + lo..r * nb + hi];
            loc[j] = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        }
        let mut has_pk = [false; 6];
        for (j, &r) in idx[..6].iter().enumerate() {
            has_pk[j] = self.pk_hist[r * nb + lo..r * nb + hi].iter().any(|&b| b);
        }
        let ipmp = has_pk[..5].iter().filter(|&&b| b).count() as f64 / 5.0;
        let mut slope4 = 0.0;
        for (j, &x) in X4.iter().enumerate() {
            slope4 += x * loc[3 - j];
        }
        let slope4 = slope4 / D4;
        let mut slope8 = 0.0;
        for (j, &x) in X8.iter().enumerate() {
            slope8 += x * loc[7 - j];
        }
        let slope8 = slope8 / D8;
        let mut fpos = [0.0f64; 6];
        let mut nf = 0;
        for (j, &r) in idx[..6].iter().enumerate() {
            if has_pk[j] {
                let row = &self.pk_hist[r * nb + lo..r * nb + hi];
                let off = row.iter().position(|&b| b).unwrap_or(0);
                let col = lo + off;
                fpos[nf] = col as f64 + self.fr_hist[r * nb + col];
                nf += 1;
            }
        }
        let fstd = if nf > 1 { std(&fpos[..nf]) } else { 1.0 };
        let amstd = std(&loc);

        let thr = p[k] - 6.0;
        let mut l = k;
        while l > 1 && p[l - 1] > thr && k - l < 10 {
            l -= 1;
        }
        let mut r = k;
        while r < nb - 2 && p[r + 1] > thr && r - k < 10 {
            r += 1;
        }
        let width = (r - l + 1) as f64;
        let f_hz = kf * self.fs / self.nfft as f64;
        Candidate {
            k,
            f: f_hz,
            x: [
                p[k] - mean_p,
                pnpr,
                phpr,
                subhr,
                ipmp,
                slope4,
                slope8,
                fstd,
                amstd,
                self.run[k].min(HIST as i64) as f64,
                self.birth_flux[k],
                width,
                (f_hz / 1000.0).log2(),
                p[k] - self.avg[k],
                flux,
                n_strong,
                p[k] - max_p,
            ],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(fs: f64, f: f64, n: usize, amp: f64) -> Vec<f64> {
        (0..n)
            .map(|i| amp * (2.0 * std::f64::consts::PI * f * i as f64 / fs).sin())
            .collect()
    }

    #[test]
    fn geometry_scales_with_rate() {
        let a = SideChain::new(16000.0);
        assert_eq!((a.nfft, a.hop, a.nb), (1024, 256, 513));
        let b = SideChain::new(48000.0);
        assert_eq!((b.nfft, b.hop, b.nb), (3072, 768, 1537));
        assert_eq!(b.kmin, 5);
        assert_eq!(b.kmax, 499);
    }

    #[test]
    fn finds_a_steady_tone() {
        let fs = 16000.0;
        let mut sc = SideChain::new(fs);
        let mut x = tone(fs, 1250.0, 32000, 0.3);
        // Add low noise so the spectrum is not degenerate.
        let mut g = crate::rng::Rng::new(1);
        for v in x.iter_mut() {
            *v += 0.001 * g.standard_normal();
        }
        let mut last = Vec::new();
        let mut frames = 0;
        sc.push(&x, |c| {
            frames += 1;
            last = c.to_vec();
        });
        assert_eq!(frames, 32000 / 256);
        assert!(!last.is_empty());
        assert!((last[0].f - 1250.0).abs() < 5.0, "f = {}", last[0].f);
        assert_eq!(last[0].x[9], HIST as f64); // long-running peak
    }

    #[test]
    fn chunking_does_not_change_frames() {
        let fs = 48000.0;
        let x = tone(fs, 2000.0, 48000, 0.2);
        let mut a = SideChain::new(fs);
        let mut b = SideChain::new(fs);
        let mut fa = Vec::new();
        let mut fb = Vec::new();
        a.push(&x, |c| fa.push(c.to_vec()));
        for ch in x.chunks(131) {
            b.push(ch, |c| fb.push(c.to_vec()));
        }
        assert_eq!(fa, fb);
    }
}
