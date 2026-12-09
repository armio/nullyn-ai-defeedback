//! PEM-prewhitened partitioned-block frequency-domain NLMS canceller.
//!
//! Audio path: `e[n] = mic[n] - yhat[n]`, where `yhat` is the adaptive
//! estimate of the speaker-to-mic feedback, formed from earlier reference
//! blocks only. The canceller therefore adds no samples of latency, provided
//! the electro-acoustic loop delay outside the processor exceeds one block.
//!
//! Adaptation follows Spriet et al. 2005 and van Waterschoot & Moonen 2011:
//! overlap-save, gradient-constrained PBFDAF NLMS on PEM-prewhitened signals
//! (LPC of the error plus an optional pitch predictor). With `tracking`
//! (v0.2, the default) a slow filter runs alongside a faster one, and a
//! path-change detector raises the fast step size and leans on the notch
//! fallback when the residual jumps.
//!
//! Port of `nullyn/closedloop/afc.py`. Every buffer is allocated in
//! [`ClosedLoopAfc::new`]; [`ClosedLoopAfc::process`] and
//! [`ClosedLoopAfc::push_ref`] do not allocate.

use crate::fft::{Fft, C64};
use crate::levinson::levinson;
use crate::notch::NotchSuppressor;
use crate::npcompat::{hanning, next_fast_len, pairwise_sum, pairwise_sum_by, round_half_even};
use crate::rng::Rng;
use crate::{block_size, RESEARCH_FS};

/// Pitch lag (samples) from which the LPC + 2-tap cascade replaces the dense
/// prewhitening FIR (issue #22).
const CASCADE_MIN_LAG: usize = 500;

/// Canceller parameters (the `ClosedLoopAFC` keyword arguments in Python).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AfcParams {
    /// Partitions of the adaptive filter (64 → 256 ms).
    pub p: usize,
    pub mu: f64,
    pub lpc_order: usize,
    pub lpc_every: usize,
    /// LPC window at 16 kHz (scaled with the rate); `None` → 1,024.
    pub lpc_win: Option<usize>,
    pub pem: bool,
    pub delta_rel: f64,
    pub adapt: bool,
    pub ltp: bool,
    pub mu_id: f64,
    pub probe_rms: f64,
    pub probe_seed: u64,
    /// Output clip level.
    pub out_fs: f64,
    /// Reference clip level.
    pub ref_fs: f64,
    pub tracking: bool,
    pub mu_fast: f64,
    pub erle_drop_db: f64,
    pub leak_on_change: f64,
    pub change_hang_blocks: Option<usize>,
    pub prefer_slow_db: f64,
    pub copy_fast_after: Option<usize>,
    pub notch_thr_unreliable: f64,
    pub notch_need_unreliable: i64,
}

impl Default for AfcParams {
    fn default() -> Self {
        Self {
            p: 64,
            mu: 0.02,
            lpc_order: 16,
            lpc_every: 4,
            lpc_win: None,
            pem: true,
            delta_rel: 1e-2,
            adapt: true,
            ltp: true,
            mu_id: 0.5,
            probe_rms: 0.05,
            probe_seed: 0,
            out_fs: 1.0,
            ref_fs: f64::INFINITY,
            tracking: true,
            mu_fast: 0.08,
            erle_drop_db: 6.0,
            leak_on_change: 1.0,
            change_hang_blocks: None,
            prefer_slow_db: 1.5,
            copy_fast_after: None,
            notch_thr_unreliable: 0.4,
            notch_need_unreliable: 1,
        }
    }
}

/// Canceller counters, as in the Python `stats()` dict.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AfcStats {
    pub gamma: f64,
    pub use_fast: bool,
    pub change_timer: u64,
    pub tracking: bool,
    pub n_path_changes: u64,
    pub n_fast_blocks: u64,
    pub n_blocks: u64,
    pub frac_fast: f64,
}

/// A window of `p` rows over a `2p`-row buffer: pushing a new newest row is
/// O(K) instead of shifting all rows (issue #20).
struct Ring<T: Copy + Default> {
    buf: Vec<T>,
    head: usize,
    p: usize,
    k: usize,
}

impl<T: Copy + Default> Ring<T> {
    fn new(p: usize, k: usize) -> Self {
        Self {
            buf: vec![T::default(); 2 * p * k],
            head: p,
            p,
            k,
        }
    }

    fn reset(&mut self) {
        self.buf.fill(T::default());
        self.head = self.p;
    }

    /// Make room for a new newest row and return it for writing.
    fn push_row(&mut self) -> &mut [T] {
        let (p, k) = (self.p, self.k);
        if self.head == 0 {
            self.buf.copy_within(0..p * k, p * k);
            self.head = p;
        }
        self.head -= 1;
        let h = self.head;
        &mut self.buf[h * k..(h + 1) * k]
    }

    /// The current window, newest row first.
    fn window(&self) -> &[T] {
        &self.buf[self.head * self.k..(self.head + self.p) * self.k]
    }

    fn window_mut(&mut self) -> &mut [T] {
        let (h, p, k) = (self.head, self.p, self.k);
        &mut self.buf[h * k..(h + p) * k]
    }
}

/// The prewhitening filter `A_f = A * (1 - b z^-T)`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Pitch {
    /// Lag in samples.
    t: usize,
    /// The coefficient of `z^-T` in the 2-tap predictor, `-min(b, 1)`.
    lt: f64,
}

/// Nullyn AI closed-loop canceller. The notch fallback is passed to
/// [`ClosedLoopAfc::process`] so the engine can share it with the notch-only
/// path, as the Python engine does.
pub struct ClosedLoopAfc {
    pub fs: f64,
    /// Block length in samples.
    pub b: usize,
    prm: AfcParams,
    kbins: usize,
    win: usize,
    n_probe: u64,
    lag_min: usize,
    lag_max: usize,
    corr_len: usize,
    smax: usize,
    lag_win: Vec<f64>,
    change_hang: u64,
    copy_fast_after: u64,
    thr0: Option<f64>,
    need0: Option<i64>,

    // filter state
    w: Vec<C64>,
    w_fast: Vec<C64>,
    x: Ring<C64>,
    xw: Ring<C64>,
    xp: Ring<f64>,
    xp0: Ring<f64>,
    prev: Vec<f64>,
    prevw: Vec<f64>,
    a: Vec<f64>,
    pitch: Option<Pitch>,
    pitch_coef: Vec<f64>,
    casc: bool,
    eh: Vec<f64>,
    eh_w: Vec<f64>,
    eh_w_fast: Vec<f64>,
    mh_w: Vec<f64>,
    kt: u64,
    k: u64,
    rng: Rng,
    lpc_win: Vec<f64>,
    pe_avg: f64,
    px_avg: f64,
    gamma: f64,
    use_fast: bool,
    fast_wins: u64,
    change_timer: u64,
    mu_fast_now: f64,
    hurt_run: u64,
    n_path_changes: u64,
    n_fast_blocks: u64,
    n_blocks: u64,

    // scratch
    fft: Fft,
    ltp_fft: Option<Fft>,
    pad: Vec<f64>,
    spec: Vec<C64>,
    espec: Vec<C64>,
    row: Vec<C64>,
    nrm: Vec<f64>,
    cxs: Vec<C64>,
    yhat_slow: Vec<f64>,
    yhat_fast: Vec<f64>,
    e_slow: Vec<f64>,
    e_fast: Vec<f64>,
    e: Vec<f64>,
    ew: Vec<f64>,
    mref: Vec<f64>,
    z: Vec<f64>,
    lpc_w: Vec<f64>,
    rr: Vec<f64>,
    a_new: Vec<f64>,
    a_tmp: Vec<f64>,
    res: Vec<f64>,
    ltp_seg_spec: Vec<C64>,
    ltp_cur_spec: Vec<C64>,
    ltp_out: Vec<f64>,
    ltp_c: Vec<f64>,
    ltp_sq: Vec<f64>,
}

impl ClosedLoopAfc {
    /// `thr0` / `need0` are the notch fallback's threshold and persistence at
    /// construction (`None` without a fallback or for the classic detector).
    pub fn new(
        fs: f64,
        block_ms: f64,
        soundcheck_s: f64,
        prm: AfcParams,
        thr0: Option<f64>,
        need0: Option<i64>,
    ) -> Self {
        let b = block_size(fs, block_ms);
        let kbins = b + 1;
        let p = prm.p.max(1);
        let ord = prm.lpc_order;
        let scale = fs / RESEARCH_FS;
        let mut win = round_half_even(prm.lpc_win.unwrap_or(1024) as f64 * scale) as usize;
        if win % 2 == 1 {
            win += 1;
        }
        let win = win.max(ord + 2);
        let n_probe = round_half_even(soundcheck_s * fs / b as f64).max(0.0) as u64;
        let lag_min = (round_half_even(40.0 * scale) as usize).max(2);
        let lag_max = (round_half_even(320.0 * scale) as usize).max(lag_min + 8);
        let corr_len = (round_half_even(256.0 * scale) as usize).max(16);
        let seg_len = corr_len + lag_max - lag_min;
        let ltp_use_fft = corr_len >= 512;
        let smax = ord + lag_max + 16;
        let lag_win = (0..=ord)
            .map(|i| {
                let v = 0.01 * i as f64;
                (-0.5 * (v * v)).exp()
            })
            .collect();
        let hop = (round_half_even(0.25 * fs / b as f64) as u64).max(1);
        let change_hang = prm.change_hang_blocks.map(|v| v as u64).unwrap_or(hop);
        let copy_fast_after = prm.copy_fast_after.map(|v| v as u64).unwrap_or(2 * hop);
        let n_res = win - ord;
        let ltp_fft = if ltp_use_fft {
            Some(Fft::new(next_fast_len(seg_len + corr_len)))
        } else {
            None
        };
        let ltp_bins = ltp_fft.as_ref().map(|f| f.bins()).unwrap_or(0);
        let ltp_n = ltp_fft.as_ref().map(|f| f.len()).unwrap_or(0);
        let fft = Fft::new(2 * b);
        let mut afc = Self {
            fs,
            b,
            prm: AfcParams { p, ..prm },
            kbins,
            win,
            n_probe,
            lag_min,
            lag_max,
            corr_len,
            smax,
            lag_win,
            change_hang,
            copy_fast_after,
            thr0,
            need0,
            w: vec![C64::default(); p * kbins],
            w_fast: vec![C64::default(); p * kbins],
            x: Ring::new(p, kbins),
            xw: Ring::new(p, kbins),
            xp: Ring::new(p, kbins),
            xp0: Ring::new(p, kbins),
            prev: vec![0.0; b],
            prevw: vec![0.0; b],
            a: vec![0.0; ord + 1],
            pitch: None,
            pitch_coef: vec![0.0; ord + 1],
            casc: false,
            eh: vec![0.0; win],
            eh_w: vec![0.0; smax],
            eh_w_fast: vec![0.0; smax],
            mh_w: vec![0.0; smax],
            kt: 0,
            k: 0,
            rng: Rng::new(prm.probe_seed),
            lpc_win: hanning(win),
            pe_avg: 0.0,
            px_avg: 0.0,
            gamma: 1.0,
            use_fast: false,
            fast_wins: 0,
            change_timer: 0,
            mu_fast_now: prm.mu_fast,
            hurt_run: 0,
            n_path_changes: 0,
            n_fast_blocks: 0,
            n_blocks: 0,
            pad: vec![0.0; 2 * b],
            spec: vec![C64::default(); kbins],
            espec: vec![C64::default(); kbins],
            row: vec![C64::default(); kbins],
            nrm: vec![0.0; kbins],
            cxs: vec![C64::default(); p * kbins],
            yhat_slow: vec![0.0; b],
            yhat_fast: vec![0.0; b],
            e_slow: vec![0.0; b],
            e_fast: vec![0.0; b],
            e: vec![0.0; b],
            ew: vec![0.0; b],
            mref: vec![0.0; b],
            z: vec![0.0; smax + b],
            lpc_w: vec![0.0; win],
            rr: vec![0.0; ord + 1],
            a_new: vec![0.0; ord + 1],
            a_tmp: vec![0.0; ord + 1],
            res: vec![0.0; n_res],
            ltp_seg_spec: vec![C64::default(); ltp_bins],
            ltp_cur_spec: vec![C64::default(); ltp_bins],
            ltp_out: vec![0.0; ltp_n],
            ltp_c: vec![0.0; lag_max - lag_min + 1],
            ltp_sq: vec![0.0; seg_len + 1],
            fft,
            ltp_fft,
        };
        afc.reset_state();
        afc
    }

    pub fn params(&self) -> &AfcParams {
        &self.prm
    }

    /// Blocks of sound-check probe after a reset.
    pub fn probe_blocks(&self) -> u64 {
        self.n_probe
    }

    fn reset_state(&mut self) {
        self.w.fill(C64::default());
        self.w_fast.fill(C64::default());
        self.x.reset();
        self.xw.reset();
        self.xp.reset();
        self.xp0.reset();
        self.prev.fill(0.0);
        self.prevw.fill(0.0);
        self.a.fill(0.0);
        self.a[0] = 1.0;
        self.pitch = None;
        self.casc = false;
        self.eh.fill(0.0);
        self.eh_w.fill(0.0);
        self.eh_w_fast.fill(0.0);
        self.mh_w.fill(0.0);
        self.kt = 0;
        self.k = 0;
        self.rng = Rng::new(self.prm.probe_seed);
        self.pe_avg = 0.0;
        self.px_avg = 0.0;
        self.gamma = 1.0;
        self.use_fast = false;
        self.fast_wins = 0;
        self.change_timer = 0;
        self.mu_fast_now = self.prm.mu_fast;
        self.hurt_run = 0;
        self.n_path_changes = 0;
        self.n_fast_blocks = 0;
        self.n_blocks = 0;
    }

    /// Reset the canceller, and the fallback's detector settings if given.
    pub fn reset(&mut self, inner: Option<&mut NotchSuppressor>) {
        self.reset_state();
        if let Some(n) = inner {
            n.reset();
            if let Some(t) = self.thr0 {
                n.set_thr(t);
            }
            if let Some(nd) = self.need0 {
                n.set_need(nd);
            }
        }
    }

    pub fn stats(&self) -> AfcStats {
        AfcStats {
            gamma: self.gamma,
            use_fast: self.use_fast,
            change_timer: self.change_timer,
            tracking: self.prm.tracking,
            n_path_changes: self.n_path_changes,
            n_fast_blocks: self.n_fast_blocks,
            n_blocks: self.n_blocks,
            frac_fast: if self.n_blocks > 0 {
                self.n_fast_blocks as f64 / self.n_blocks as f64
            } else {
                0.0
            },
        }
    }

    /// The prewhitening FIR `y = A_f * x` with history `st` (length `smax`),
    /// which is advanced by one block.
    fn fir(
        a: &[f64],
        pitch: Option<Pitch>,
        pitch_coef: &[f64],
        casc: bool,
        z: &mut [f64],
        smax: usize,
        x: &[f64],
        st: &mut [f64],
        y: &mut [f64],
    ) {
        let b = x.len();
        z[..smax].copy_from_slice(st);
        z[smax..smax + b].copy_from_slice(x);
        let ord = a.len() - 1;
        match (pitch, casc) {
            (Some(p), true) => {
                // r[j] = sum_k A[k] z[smax - T + j - k]; y[i] = r[T+i] - b r[i].
                let bb = -p.lt;
                for i in 0..b {
                    let mut r_hi = 0.0;
                    let mut r_lo = 0.0;
                    for kk in (0..=ord).rev() {
                        r_hi += z[smax + i - kk] * a[kk];
                        r_lo += z[smax + i - p.t - kk] * a[kk];
                    }
                    y[i] = r_hi - bb * r_lo;
                }
            }
            (Some(p), false) => {
                // Dense A_f = [A, 0, …, 0, A * lt]: only the non-zero taps.
                for i in 0..b {
                    let mut acc = 0.0;
                    for kk in (0..=ord).rev() {
                        acc += z[smax + i - p.t - kk] * pitch_coef[kk];
                    }
                    for kk in (0..=ord).rev() {
                        acc += z[smax + i - kk] * a[kk];
                    }
                    y[i] = acc;
                }
            }
            (None, _) => {
                for i in 0..b {
                    let mut acc = 0.0;
                    for kk in (0..=ord).rev() {
                        acc += z[smax + i - kk] * a[kk];
                    }
                    y[i] = acc;
                }
            }
        }
        st.copy_from_slice(&z[b..b + smax]);
    }

    /// `irfft(sum(X * W, axis=0), 2B)[B:]` into `out`.
    fn yhat(&mut self, fast: bool, slow_out: bool) {
        let k = self.kbins;
        let p = self.prm.p;
        let xs = self.x.window();
        let w = if fast { &self.w_fast } else { &self.w };
        for (bin, s) in self.spec.iter_mut().enumerate() {
            *s = xs[bin] * w[bin];
        }
        for row in 1..p {
            let xr = &xs[row * k..(row + 1) * k];
            let wr = &w[row * k..(row + 1) * k];
            for ((s, &xv), &wv) in self.spec.iter_mut().zip(xr).zip(wr) {
                *s += xv * wv;
            }
        }
        let out = if slow_out {
            &mut self.yhat_slow
        } else {
            &mut self.yhat_fast
        };
        let b = self.b;
        self.fft.irfft_slice(&self.spec, b, out);
    }

    /// Normaliser shared by both filters' updates: `sum(Xp) + delta_rel *
    /// mean(sum(Xp)) + 1e-12`, and `conj(X_s)`.
    fn adapt_shared(&mut self) {
        let k = self.kbins;
        let p = self.prm.p;
        {
            let xs = if self.prm.pem {
                self.xw.window()
            } else {
                self.x.window()
            };
            for (c, &v) in self.cxs.iter_mut().zip(xs.iter()) {
                *c = v.conj();
            }
        }
        let xp = self.xp.window();
        self.nrm.copy_from_slice(&xp[..k]);
        for row in 1..p {
            for (n, &v) in self.nrm.iter_mut().zip(&xp[row * k..(row + 1) * k]) {
                *n += v;
            }
        }
        let m = pairwise_sum(&self.nrm) / k as f64;
        let add = self.prm.delta_rel * m;
        for n in self.nrm.iter_mut() {
            *n = *n + add + 1e-12;
        }
    }

    /// Gradient-constrained PEM NLMS update of one filter, in place.
    fn adapt(&mut self, fast: bool, mu: f64) {
        if !(self.prm.adapt && mu > 0.0) {
            return;
        }
        let b = self.b;
        let k = self.kbins;
        let p = self.prm.p;
        {
            let e = if fast { &self.e_fast } else { &self.e_slow };
            if self.prm.pem {
                let st = if fast {
                    &mut self.eh_w_fast
                } else {
                    &mut self.eh_w
                };
                Self::fir(
                    &self.a,
                    self.pitch,
                    &self.pitch_coef,
                    self.casc,
                    &mut self.z,
                    self.smax,
                    e,
                    st,
                    &mut self.ew,
                );
            } else {
                self.ew.copy_from_slice(e);
            }
        }
        self.pad[..b].fill(0.0);
        self.pad[b..].copy_from_slice(&self.ew);
        self.fft.rfft(&self.pad, &mut self.espec);
        // E / nrm the way NumPy divides complex by real: multiply by 1/nrm.
        for (e, &n) in self.espec.iter_mut().zip(self.nrm.iter()) {
            let s = 1.0 / n;
            *e = C64::new(e.re * s, e.im * s);
        }
        let w = if fast { &mut self.w_fast } else { &mut self.w };
        for row in 0..p {
            let cx = &self.cxs[row * k..(row + 1) * k];
            for ((g, &c), &e) in self.row.iter_mut().zip(cx).zip(self.espec.iter()) {
                *g = c * e;
            }
            self.fft.constrain(&self.row, b, &mut self.spec);
            for (wv, &r) in w[row * k..(row + 1) * k].iter_mut().zip(self.spec.iter()) {
                *wv += C64::new(r.re * mu, r.im * mu);
            }
        }
    }

    /// Sound-check identification: plain open-loop NLMS; output is probe noise.
    fn probe_step(&mut self, x: &[f64], out: &mut [f64]) {
        let b = self.b;
        let k = self.kbins;
        let p = self.prm.p;
        self.yhat(false, true);
        for i in 0..b {
            self.e[i] = x[i] - self.yhat_slow[i];
        }
        self.pad[..b].fill(0.0);
        self.pad[b..].copy_from_slice(&self.e);
        self.fft.rfft(&self.pad, &mut self.espec);
        let xp0 = self.xp0.window();
        self.nrm.copy_from_slice(&xp0[..k]);
        for row in 1..p {
            for (n, &v) in self.nrm.iter_mut().zip(&xp0[row * k..(row + 1) * k]) {
                *n += v;
            }
        }
        let m = pairwise_sum(&self.nrm) / k as f64;
        let add = self.prm.delta_rel * m;
        for (e, n) in self.espec.iter_mut().zip(self.nrm.iter_mut()) {
            *n = *n + add + 1e-12;
            let s = 1.0 / *n;
            *e = C64::new(e.re * s, e.im * s);
        }
        let mu = self.prm.mu_id;
        let xs = self.x.window();
        for row in 0..p {
            let xr = &xs[row * k..(row + 1) * k];
            for ((g, &xv), &e) in self.row.iter_mut().zip(xr).zip(self.espec.iter()) {
                *g = xv.conj() * e;
            }
            self.fft.constrain(&self.row, b, &mut self.spec);
            for (wv, &r) in self.w[row * k..(row + 1) * k]
                .iter_mut()
                .zip(self.spec.iter())
            {
                *wv += C64::new(mu * r.re, mu * r.im);
            }
        }
        for o in out.iter_mut() {
            *o = self.rng.standard_normal() * self.prm.probe_rms;
        }
    }

    fn set_notch_mode(&self, inner: &mut Option<&mut NotchSuppressor>, unreliable: bool) {
        let (Some(n), Some(thr0)) = (inner.as_deref_mut(), self.thr0) else {
            return;
        };
        if unreliable {
            n.set_thr(thr0.min(self.prm.notch_thr_unreliable));
            if let Some(need0) = self.need0 {
                n.set_need(need0.min(self.prm.notch_need_unreliable));
            }
        } else {
            n.set_thr(thr0);
            if let Some(need0) = self.need0 {
                n.set_need(need0);
            }
        }
    }

    #[inline]
    fn db_ratio(db: f64) -> f64 {
        10f64.powf(db / 10.0)
    }

    /// Cancel predicted feedback in one block (`x.len() == self.b`) and run
    /// the notch fallback. Writes the output block to `out`.
    pub fn process(&mut self, x: &[f64], mut inner: Option<&mut NotchSuppressor>, out: &mut [f64]) {
        let b = self.b;
        assert!(
            x.len() == b && out.len() == b,
            "ClosedLoopAfc::process expects blocks of {b}"
        );
        self.kt += 1;
        if self.kt <= self.n_probe {
            self.probe_step(x, out);
            return;
        }
        if self.kt == self.n_probe + 1 && self.n_probe > 0 {
            self.xp.window_mut().fill(0.0);
            self.xw.window_mut().fill(C64::default());
            if self.prm.tracking {
                self.w_fast.copy_from_slice(&self.w);
            }
        }
        let tracking = self.prm.tracking;

        self.yhat(false, true);
        for i in 0..b {
            self.e_slow[i] = x[i] - self.yhat_slow[i];
        }
        let pe_slow = {
            let e = &self.e_slow;
            pairwise_sum_by(b, |i| e[i] * e[i]) / b as f64
        };
        let px = pairwise_sum_by(b, |i| x[i] * x[i]) / b as f64 + 1e-16;
        let pe_fast = if tracking {
            self.yhat(true, false);
            for i in 0..b {
                self.e_fast[i] = x[i] - self.yhat_fast[i];
            }
            let e = &self.e_fast;
            pairwise_sum_by(b, |i| e[i] * e[i]) / b as f64
        } else {
            pe_slow
        };

        let erle_slow = 10.0 * (px / (pe_slow + 1e-16)).log10();
        if self.pe_avg <= 0.0 {
            self.pe_avg = pe_slow;
            self.px_avg = px;
        }
        let erle_avg = 10.0 * ((self.px_avg + 1e-16) / (self.pe_avg + 1e-16)).log10();
        let jump = pe_slow > self.pe_avg * Self::db_ratio(self.prm.erle_drop_db);
        let dropped = (erle_avg - erle_slow) >= self.prm.erle_drop_db;
        // A path change: a jump or ERLE drop from a previously good slow model
        // to a poor one. Speech onsets keep high ERLE; cold start is excluded.
        let erle_floor = 3.0;
        let had_good = erle_avg >= 6.0;
        let path_change = tracking
            && self.kt > self.n_probe + 8
            && had_good
            && (jump || dropped || pe_slow > px)
            && erle_slow < erle_floor;
        if path_change {
            self.change_timer = self.change_hang;
            self.mu_fast_now = 0.2f64.min(self.prm.mu_fast.max(4.0 * self.prm.mu));
            let leak = self.prm.leak_on_change;
            if 0.0 < leak && leak < 1.0 {
                for v in self.w_fast.iter_mut() {
                    *v = C64::new(v.re * leak, v.im * leak);
                }
            }
            self.n_path_changes += 1;
        }

        let (use_fast_yhat, pe_sel) = if tracking {
            let fast_better = pe_fast * Self::db_ratio(self.prm.prefer_slow_db) < pe_slow;
            if fast_better && erle_slow < 6.0 {
                self.fast_wins += 1;
            } else {
                self.fast_wins = 0;
            }
            if self.change_timer > 0 && erle_slow < 6.0 {
                self.use_fast = true;
            } else if self.fast_wins >= 4 {
                self.use_fast = true;
            } else if erle_slow >= 3.0 || pe_slow <= pe_fast {
                self.use_fast = false;
            }
            (self.use_fast, if self.use_fast { pe_fast } else { pe_slow })
        } else {
            (false, pe_slow)
        };

        if self.change_timer > 0 && !path_change {
            self.change_timer -= 1;
            if self.change_timer == 0 {
                self.mu_fast_now = self.prm.mu_fast;
            }
        }
        self.pe_avg = 0.9 * self.pe_avg + 0.1 * pe_slow;
        self.px_avg = 0.9 * self.px_avg + 0.1 * px;
        self.n_blocks += 1;
        if self.use_fast {
            self.n_fast_blocks += 1;
        }

        // Back off only after several blocks where the prediction is louder
        // than the microphone.
        if tracking && pe_sel > px {
            self.hurt_run += 1;
        } else {
            self.hurt_run = 0;
        }
        if self.hurt_run >= 3 {
            let target = px / (pe_sel + 1e-16);
            self.gamma = 0.8 * self.gamma + 0.2 * target.clamp(0.0, 1.0);
        } else {
            self.gamma = 0.8 * self.gamma + 0.2 * 1.0;
        }
        {
            let yhat = if use_fast_yhat {
                &self.yhat_fast
            } else {
                &self.yhat_slow
            };
            for i in 0..b {
                self.e[i] = x[i] - self.gamma * yhat[i];
            }
        }

        let unreliable = tracking && (self.change_timer > 0 || self.gamma < 0.7);
        self.set_notch_mode(&mut inner, unreliable);

        if self.prm.adapt && self.prm.mu > 0.0 {
            self.adapt_shared();
            self.adapt(false, self.prm.mu);
            if tracking {
                self.adapt(true, self.mu_fast_now);
                if self.fast_wins >= self.copy_fast_after && pe_fast < px {
                    self.w.copy_from_slice(&self.w_fast);
                    self.eh_w.copy_from_slice(&self.eh_w_fast);
                    self.fast_wins = 0;
                }
            }
            let win = self.win;
            if win >= b {
                self.eh.copy_within(b.., 0);
                self.eh[win - b..].copy_from_slice(&self.e);
            } else {
                self.eh.copy_from_slice(&self.e[b - win..]);
            }
            self.k += 1;
            let every = if tracking && self.change_timer > 0 {
                1
            } else {
                self.prm.lpc_every.max(1) as u64
            };
            if self.prm.pem && self.k % every == 0 {
                self.update_lpc();
            }
        }

        match inner {
            Some(n) => n.process(&self.e, out),
            None => out.copy_from_slice(&self.e),
        }
        let lim = self.prm.out_fs;
        for v in out.iter_mut() {
            *v = v.clamp(-lim, lim);
        }
    }

    fn update_lpc(&mut self) {
        let n = self.win;
        let ord = self.prm.lpc_order;
        for i in 0..n {
            self.lpc_w[i] = self.eh[i] * self.lpc_win[i];
        }
        for lag in 0..=ord {
            let w = &self.lpc_w;
            let mut acc = 0.0;
            for i in 0..n - lag {
                acc += w[i] * w[i + lag];
            }
            self.rr[lag] = acc;
        }
        if !(self.rr[0] > 1e-12) {
            return;
        }
        for (r, &lw) in self.rr.iter_mut().zip(self.lag_win.iter()) {
            *r *= lw;
        }
        self.rr[0] *= 1.0001;
        if levinson(&self.rr, &mut self.a_new, &mut self.a_tmp) {
            self.a.copy_from_slice(&self.a_new);
        }
        let mut pitch = None;
        let mut casc = false;
        if self.prm.ltp {
            // res = convolve(eh, A, "valid")
            let nres = self.res.len();
            for j in 0..nres {
                let mut acc = 0.0;
                for kk in (0..=ord).rev() {
                    acc += self.eh[j + ord - kk] * self.a[kk];
                }
                self.res[j] = acc;
            }
            let cl = self.corr_len;
            let left = cl + self.lag_max;
            let right = self.lag_min;
            if nres > left {
                let seg_start = nres - left;
                let seg_len = left - right;
                let cur_start = nres - cl;
                let nlag = seg_len - cl + 1;
                self.correlate_valid(seg_start, seg_len, cur_start, nlag);
                // Energy of each length-corr_len window of seg (cumsum, then differences).
                self.ltp_sq[0] = 0.0;
                for i in 0..seg_len {
                    let v = self.res[seg_start + i];
                    self.ltp_sq[i + 1] = self.ltp_sq[i] + v * v;
                }
                // Reversed so index j means lag lag_min + j.
                let mut best = 0.0;
                let mut best_j = 0usize;
                let mut first = true;
                for j in 0..nlag {
                    let m = nlag - 1 - j;
                    let c = self.ltp_c[m];
                    let den = (self.ltp_sq[cl + m] - self.ltp_sq[m]) + 1e-12;
                    let sc = if c > 0.0 { c * c / den } else { 0.0 };
                    if first || sc > best {
                        best = sc;
                        best_j = j;
                        first = false;
                    }
                }
                let m = nlag - 1 - best_j;
                let den = (self.ltp_sq[cl + m] - self.ltp_sq[m]) + 1e-12;
                let bt = self.ltp_c[m] / den;
                let t = self.lag_min + best_j;
                let cur = &self.res[cur_start..cur_start + cl];
                let mut ee = 0.0;
                for &v in cur {
                    ee += v * v;
                }
                if t > 0 && best / (ee + 1e-12) > 0.2 {
                    let lt = -bt.min(1.0);
                    pitch = Some(Pitch { t, lt });
                    casc = t >= CASCADE_MIN_LAG;
                    for kk in 0..=ord {
                        self.pitch_coef[kk] = self.a[kk] * lt;
                    }
                }
            }
        }
        self.pitch = pitch;
        self.casc = casc;
    }

    /// `np.correlate(seg, cur, "valid")` into `ltp_c` (by FFT when long).
    fn correlate_valid(&mut self, seg_start: usize, seg_len: usize, cur_start: usize, nlag: usize) {
        let cl = self.corr_len;
        if let Some(f) = self.ltp_fft.as_mut() {
            let nf = f.len();
            {
                let rb = f.real_buf_mut();
                rb[..seg_len].copy_from_slice(&self.res[seg_start..seg_start + seg_len]);
                rb[seg_len..].fill(0.0);
            }
            f.rfft_buf(&mut self.ltp_seg_spec);
            {
                let rb = f.real_buf_mut();
                for i in 0..cl {
                    rb[i] = self.res[cur_start + cl - 1 - i];
                }
                rb[cl..nf].fill(0.0);
            }
            f.rfft_buf(&mut self.ltp_cur_spec);
            for (a, &b) in self.ltp_seg_spec.iter_mut().zip(self.ltp_cur_spec.iter()) {
                *a *= b;
            }
            f.irfft(&self.ltp_seg_spec, &mut self.ltp_out);
            self.ltp_c[..nlag].copy_from_slice(&self.ltp_out[cl - 1..cl - 1 + nlag]);
        } else {
            for m in 0..nlag {
                let mut acc = 0.0;
                for i in 0..cl {
                    acc += self.res[seg_start + m + i] * self.res[cur_start + i];
                }
                self.ltp_c[m] = acc;
            }
        }
    }

    /// Accept one block of speaker-feed (reference) samples, `m.len() == self.b`.
    pub fn push_ref(&mut self, m: &[f64]) {
        let b = self.b;
        assert!(
            m.len() == b,
            "ClosedLoopAfc::push_ref expects blocks of {b}"
        );
        let lim = self.prm.ref_fs;
        for (d, &v) in self.mref.iter_mut().zip(m.iter()) {
            *d = v.clamp(-lim, lim);
        }
        self.pad[..b].copy_from_slice(&self.prev);
        self.pad[b..].copy_from_slice(&self.mref);
        {
            let row = self.x.push_row();
            self.fft.rfft(&self.pad, row);
        }
        self.prev.copy_from_slice(&self.mref);
        if self.prm.pem {
            Self::fir(
                &self.a,
                self.pitch,
                &self.pitch_coef,
                self.casc,
                &mut self.z,
                self.smax,
                &self.mref,
                &mut self.mh_w,
                &mut self.ew,
            );
            self.pad[..b].copy_from_slice(&self.prevw);
            self.pad[b..].copy_from_slice(&self.ew);
            {
                let row = self.xw.push_row();
                self.fft.rfft(&self.pad, row);
            }
            self.prevw.copy_from_slice(&self.ew);
        }
        let k = self.kbins;
        {
            let src = if self.prm.pem { &self.xw } else { &self.x };
            let h = src.head;
            let row = &src.buf[h * k..(h + 1) * k];
            let dst = self.xp.push_row();
            for (d, c) in dst.iter_mut().zip(row) {
                let a = c.re.hypot(c.im);
                *d = a * a;
            }
        }
        if self.n_probe > 0 && self.kt <= self.n_probe {
            let h = self.x.head;
            let row = &self.x.buf[h * k..(h + 1) * k];
            let dst = self.xp0.push_row();
            for (d, c) in dst.iter_mut().zip(row) {
                let a = c.re.hypot(c.im);
                *d = a * a;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms(v: &[f64]) -> f64 {
        (v.iter().map(|a| a * a).sum::<f64>() / v.len() as f64).sqrt()
    }

    /// A fixed feedback path is cancelled: with no source, the residual of a
    /// mic that only hears the (delayed, scaled) reference goes towards zero.
    #[test]
    fn cancels_a_static_path() {
        for fs in [16000.0, 48000.0] {
            let mut afc = ClosedLoopAfc::new(
                fs,
                4.0,
                0.0,
                AfcParams {
                    p: 8,
                    ..Default::default()
                },
                None,
                None,
            );
            let b = afc.b;
            let delay = b + 7;
            let n_blocks = (3.0 * fs) as usize / b;
            let mut g = Rng::new(9);
            let spk: Vec<f64> = (0..n_blocks * b + delay)
                .map(|_| 0.1 * g.standard_normal())
                .collect();
            let mut out = vec![0.0; b];
            let mut first = 0.0;
            let mut last = 0.0;
            for blk in 0..n_blocks {
                let i0 = blk * b + delay;
                let mic: Vec<f64> = (0..b).map(|i| 0.5 * spk[i0 + i - delay]).collect();
                afc.process(&mic, None, &mut out);
                afc.push_ref(&spk[i0..i0 + b]);
                if blk == 5 {
                    first = rms(&out) / rms(&mic);
                }
                last = rms(&out) / rms(&mic);
            }
            assert!(
                last < 0.3 * first,
                "fs={fs}: residual ratio {first} -> {last}"
            );
        }
    }

    /// The pitch predictor locks onto a voiced residual: the dense FIR at
    /// 16 kHz, and the LPC + 2-tap cascade for long lags at 48 kHz.
    #[test]
    fn pitch_predictor_engages() {
        for (fs, f0, cascade) in [(16000.0, 150.0, false), (48000.0, 70.0, true)] {
            let mut afc = ClosedLoopAfc::new(fs, 4.0, 0.0, AfcParams::default(), None, None);
            let b = afc.b;
            let period = fs / f0;
            let mut g = Rng::new(1);
            let mut ph = 0.0;
            let mut s = 0.0;
            let mut mic = vec![0.0; b];
            let mut out = vec![0.0; b];
            let zeros = vec![0.0; b];
            for _ in 0..(fs as usize / b) {
                for v in mic.iter_mut() {
                    ph += 1.0;
                    let pulse = if ph >= period {
                        ph -= period;
                        1.0
                    } else {
                        0.0
                    };
                    s = 0.9 * s + pulse;
                    *v = 0.05 * s + 1e-3 * g.standard_normal();
                }
                afc.process(&mic, None, &mut out);
                afc.push_ref(&zeros);
            }
            let p = afc.pitch.expect("pitch found");
            // Any multiple of the period is a valid pitch lag.
            let r = p.t as f64 / period;
            assert!(
                r.round() >= 1.0 && (r - r.round()).abs() * period <= 1.5,
                "fs={fs}: T={} period {period}",
                p.t
            );
            assert_eq!(afc.casc, cascade, "fs={fs}");
        }
    }

    #[test]
    fn soundcheck_outputs_probe_noise_then_audio() {
        let fs = 16000.0;
        let mut afc = ClosedLoopAfc::new(
            fs,
            4.0,
            0.1,
            AfcParams {
                p: 8,
                ..Default::default()
            },
            None,
            None,
        );
        let b = afc.b;
        assert_eq!(afc.probe_blocks(), 25);
        let mic = vec![0.0; b];
        let mut out = vec![0.0; b];
        afc.process(&mic, None, &mut out);
        let r = rms(&out);
        assert!(r > 0.02 && r < 0.08, "probe rms {r}");
        for _ in 0..30 {
            afc.process(&mic, None, &mut out);
            afc.push_ref(&mic);
        }
        assert!(out.iter().all(|v| *v == 0.0));
    }
}
