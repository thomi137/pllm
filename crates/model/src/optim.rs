//! AdamW, written out (design.md D10).
//!
//! candle-nn has an AdamW, and this one computes exactly the same numbers
//! (`matches_candle_bit_for_bit`). It exists because candle's keeps its
//! moments and step counter in private fields: a training run that uses it
//! cannot be saved and continued (M7). Here the whole state is three
//! things, all public: the update count `t`, and per parameter the running
//! mean of the gradient `m` and of its square `v`.
//!
//! One update, for every parameter θ with gradient g (book: Optimization):
//!
//! ```text
//! t  = t + 1
//! m  = β1·m + (1 − β1)·g              running mean of g
//! v  = β2·v + (1 − β2)·g²             running mean of g²
//! m̂  = m / (1 − β1^t)                 bias correction: m, v start at 0
//! v̂  = v / (1 − β2^t)
//! θ  = θ·(1 − η·λ) − η·m̂ / (√v̂ + ε)   decoupled weight decay, then the step
//! ```
//!
//! The operations run in the same order as candle's, so that float
//! rounding is identical too.

use std::collections::HashMap;
use std::path::Path;

use candle_core::backprop::GradStore;
use candle_core::{Device, Result, Tensor, Var};
use candle_nn::VarMap;

/// The hyperparameters. Defaults are candle's (and PyTorch's AdamW).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamWParams {
    /// η, set from the schedule before every step.
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    /// λ. Applied to every parameter, LayerNorm and embeddings included,
    /// as candle does.
    pub weight_decay: f64,
}

impl Default for AdamWParams {
    fn default() -> Self {
        AdamWParams {
            lr: 1e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
        }
    }
}

/// One parameter and its two moments, all [same shape as the parameter].
struct Slot {
    name: String,
    theta: Var,
    m: Tensor,
    v: Tensor,
}

pub struct AdamW {
    /// Sorted by name, so the state file and every loop over it have one
    /// fixed order. (VarMap is a HashMap; its order changes run to run.)
    slots: Vec<Slot>,
    /// Updates done so far. The bias correction depends on it.
    t: usize,
    pub params: AdamWParams,
}

impl AdamW {
    /// Moments at zero, t = 0: an optimiser that has never stepped.
    pub fn new(varmap: &VarMap, params: AdamWParams) -> Result<Self> {
        let mut named: Vec<(String, Var)> = varmap
            .data()
            .lock()
            .unwrap()
            .iter()
            .map(|(name, var)| (name.clone(), var.clone()))
            .collect();
        named.sort_by(|a, b| a.0.cmp(&b.0));

        let mut slots = Vec::with_capacity(named.len());
        for (name, theta) in named {
            let m = theta.as_tensor().zeros_like()?;
            let v = theta.as_tensor().zeros_like()?;
            slots.push(Slot { name, theta, m, v });
        }
        Ok(AdamW {
            slots,
            t: 0,
            params,
        })
    }

    /// Updates done so far.
    pub fn t(&self) -> usize {
        self.t
    }

    /// Backpropagates `loss` and applies one update.
    pub fn backward_step(&mut self, loss: &Tensor) -> Result<()> {
        let grads = loss.backward()?;
        self.step(&grads)
    }

    /// One update from already computed gradients. A parameter without a
    /// gradient keeps its value and its moments, as in candle.
    pub fn step(&mut self, grads: &GradStore) -> Result<()> {
        self.t += 1;
        let AdamWParams {
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
        } = self.params;
        let scale_m = 1.0 / (1.0 - beta1.powi(self.t as i32));
        let scale_v = 1.0 / (1.0 - beta2.powi(self.t as i32));

        for slot in &mut self.slots {
            let Some(g) = grads.get(&slot.theta) else {
                continue;
            };
            let m = ((&slot.m * beta1)? + (g * (1.0 - beta1))?)?;
            let v = ((&slot.v * beta2)? + (g.sqr()? * (1.0 - beta2))?)?;
            let m_hat = (&m * scale_m)?;
            let v_hat = (&v * scale_v)?;
            let decayed = (slot.theta.as_tensor() * (1.0 - lr * weight_decay))?;
            let step = (m_hat / (v_hat.sqrt()? + eps)?)?;
            slot.theta.set(&(decayed - (step * lr)?)?)?;
            slot.m = m;
            slot.v = v;
        }
        Ok(())
    }

    /// Writes `m.<name>` and `v.<name>` for every parameter to a
    /// safetensors file. `t` is not a tensor; the caller stores it.
    pub fn save_moments(&self, path: &Path) -> Result<()> {
        let mut tensors = HashMap::new();
        for slot in &self.slots {
            tensors.insert(format!("m.{}", slot.name), slot.m.clone());
            tensors.insert(format!("v.{}", slot.name), slot.v.clone());
        }
        candle_core::safetensors::save(&tensors, path)
    }

    /// Restores moments written by [`save_moments`](Self::save_moments)
    /// and sets the update count to `t`.
    ///
    /// The file must hold exactly this optimiser's parameters, in their
    /// shapes: a missing, extra or reshaped moment is an error, never a
    /// silent zero.
    pub fn load_moments(&mut self, path: &Path, t: usize, device: &Device) -> Result<()> {
        let mut tensors = candle_core::safetensors::load(path, device)?;
        for slot in &mut self.slots {
            for (kind, target) in [("m", &mut slot.m), ("v", &mut slot.v)] {
                let key = format!("{kind}.{}", slot.name);
                let Some(saved) = tensors.remove(&key) else {
                    candle_core::bail!("optimizer state has no {key:?}");
                };
                if saved.shape() != slot.theta.shape() {
                    candle_core::bail!(
                        "optimizer state {key:?} has shape {:?}, parameter has {:?}",
                        saved.shape(),
                        slot.theta.shape()
                    );
                }
                *target = saved;
            }
        }
        if let Some(extra) = tensors.keys().next() {
            candle_core::bail!("optimizer state has {extra:?}, which is not a parameter here");
        }
        self.t = t;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::DType;
    use candle_nn::{Optimizer, ParamsAdamW, VarBuilder};

    use crate::data::{BatchShape, Dataset, Rng, Split};
    use crate::lm::{LanguageModel, Mode};
    use crate::transformer::{Config, Gpt};

    fn cfg() -> Config {
        Config {
            vocab_size: 5,
            block_size: 8,
            n_embd: 16,
            n_head: 2,
            n_layer: 2,
            dropout: 0.0,
        }
    }

    /// Two models with the same initial weights: candle cannot seed its
    /// init, so the second is a copy of the first.
    fn twin_models() -> ((Gpt, VarMap), (Gpt, VarMap)) {
        let dev = Device::Cpu;
        let a = VarMap::new();
        let ma = Gpt::new(&cfg(), VarBuilder::from_varmap(&a, DType::F32, &dev)).unwrap();
        let b = VarMap::new();
        let mb = Gpt::new(&cfg(), VarBuilder::from_varmap(&b, DType::F32, &dev)).unwrap();
        copy_weights(&a, &b);
        ((ma, a), (mb, b))
    }

    fn copy_weights(from: &VarMap, to: &VarMap) {
        let from = from.data().lock().unwrap();
        let to = to.data().lock().unwrap();
        for (name, var) in from.iter() {
            to[name].set(&var.as_tensor().copy().unwrap()).unwrap();
        }
    }

    fn weights(varmap: &VarMap) -> Vec<(String, Vec<f32>)> {
        let data = varmap.data().lock().unwrap();
        let mut out: Vec<(String, Vec<f32>)> = data
            .iter()
            .map(|(n, v)| {
                (
                    n.clone(),
                    v.as_tensor().flatten_all().unwrap().to_vec1().unwrap(),
                )
            })
            .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    fn data() -> Dataset {
        let tokens: Vec<u32> = (0..600).map(|i| ((i * 7 + i / 3) % 5) as u32).collect();
        Dataset::new(tokens, 5, 0.1)
    }

    const SHAPE: BatchShape = BatchShape { batch: 4, block: 8 };

    /// `steps` updates with our AdamW, batches from `rng`.
    fn run_ours(model: &Gpt, opt: &mut AdamW, steps: usize, rng: &mut Rng) {
        let data = data();
        for _ in 0..steps {
            let (x, y) = data.batch(Split::Train, SHAPE, rng, &Device::Cpu).unwrap(); // [B, T]
            let loss = model.loss(&x, &y, Mode::Train).unwrap();
            opt.backward_step(&loss).unwrap();
        }
    }

    #[test]
    fn matches_candle_bit_for_bit() {
        let ((ours_model, ours_vars), (theirs_model, theirs_vars)) = twin_models();
        let lr = 3e-3;
        let mut ours = AdamW::new(
            &ours_vars,
            AdamWParams {
                lr,
                ..AdamWParams::default()
            },
        )
        .unwrap();
        let mut theirs = candle_nn::AdamW::new(
            theirs_vars.all_vars(),
            ParamsAdamW {
                lr,
                ..ParamsAdamW::default()
            },
        )
        .unwrap();

        let data = data();
        let (mut r1, mut r2) = (Rng::new(9), Rng::new(9));
        for _ in 0..50 {
            let (x, y) = data
                .batch(Split::Train, SHAPE, &mut r1, &Device::Cpu)
                .unwrap();
            ours.backward_step(&ours_model.loss(&x, &y, Mode::Train).unwrap())
                .unwrap();
            let (x, y) = data
                .batch(Split::Train, SHAPE, &mut r2, &Device::Cpu)
                .unwrap();
            theirs
                .backward_step(&theirs_model.loss(&x, &y, Mode::Train).unwrap())
                .unwrap();
        }

        let (a, b) = (weights(&ours_vars), weights(&theirs_vars));
        assert_eq!(a.len(), b.len());
        for ((name, wa), (_, wb)) in a.iter().zip(&b) {
            assert_eq!(wa, wb, "{name} differs from candle's AdamW after 50 steps");
        }
        // And the weights did move: equal because both trained, not because
        // neither did.
        let ((_, fresh), _) = twin_models();
        assert_ne!(weights(&fresh), a);
    }

    #[test]
    fn saved_and_restored_state_continues_as_if_never_stopped() {
        let dir = std::env::temp_dir().join(format!("pllm-{}-adamw", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("optimizer.safetensors");
        let ((m1, v1), (m2, v2)) = twin_models();
        let params = AdamWParams::default();

        // Straight through: 20 updates.
        let mut straight = AdamW::new(&v1, params).unwrap();
        run_ours(&m1, &mut straight, 20, &mut Rng::new(3));

        // Stopped: 10 updates, save, a *new* optimiser restored, 10 more.
        let mut rng = Rng::new(3);
        let mut first = AdamW::new(&v2, params).unwrap();
        run_ours(&m2, &mut first, 10, &mut rng);
        first.save_moments(&path).unwrap();
        let t = first.t();
        drop(first);
        let mut second = AdamW::new(&v2, params).unwrap();
        second.load_moments(&path, t, &Device::Cpu).unwrap();
        run_ours(&m2, &mut second, 10, &mut rng);

        assert_eq!(second.t(), 20);
        assert_eq!(weights(&v1), weights(&v2));
    }

    #[test]
    fn fresh_moments_after_a_stop_give_a_different_run() {
        // The reason M7 exists: weights alone are not the training state.
        let ((m1, v1), (m2, v2)) = twin_models();
        let params = AdamWParams::default();
        let mut straight = AdamW::new(&v1, params).unwrap();
        run_ours(&m1, &mut straight, 20, &mut Rng::new(3));

        let mut rng = Rng::new(3);
        run_ours(&m2, &mut AdamW::new(&v2, params).unwrap(), 10, &mut rng);
        run_ours(&m2, &mut AdamW::new(&v2, params).unwrap(), 10, &mut rng);

        assert_ne!(weights(&v1), weights(&v2));
    }

    #[test]
    fn load_rejects_state_of_another_model() {
        let dir = std::env::temp_dir().join(format!("pllm-{}-adamw-other", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("optimizer.safetensors");

        let ((_, vars), _) = twin_models();
        AdamW::new(&vars, AdamWParams::default())
            .unwrap()
            .save_moments(&path)
            .unwrap();

        // Wider model: every moment has the wrong shape.
        let wide = VarMap::new();
        let wide_cfg = Config {
            n_embd: 32,
            ..cfg()
        };
        Gpt::new(
            &wide_cfg,
            VarBuilder::from_varmap(&wide, DType::F32, &Device::Cpu),
        )
        .unwrap();
        let mut opt = AdamW::new(&wide, AdamWParams::default()).unwrap();
        assert!(opt.load_moments(&path, 5, &Device::Cpu).is_err());

        // Deeper model: block2's moments are missing from the file.
        let deep = VarMap::new();
        let deep_cfg = Config {
            n_layer: 3,
            ..cfg()
        };
        Gpt::new(
            &deep_cfg,
            VarBuilder::from_varmap(&deep, DType::F32, &Device::Cpu),
        )
        .unwrap();
        let mut opt = AdamW::new(&deep, AdamWParams::default()).unwrap();
        assert!(opt.load_moments(&path, 5, &Device::Cpu).is_err());

        // Shallower model: the file has moments for a block it lacks.
        let shallow = VarMap::new();
        let shallow_cfg = Config {
            n_layer: 1,
            ..cfg()
        };
        Gpt::new(
            &shallow_cfg,
            VarBuilder::from_varmap(&shallow, DType::F32, &Device::Cpu),
        )
        .unwrap();
        let mut opt = AdamW::new(&shallow, AdamWParams::default()).unwrap();
        assert!(opt.load_moments(&path, 5, &Device::Cpu).is_err());
    }
}
