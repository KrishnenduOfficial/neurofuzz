#![allow(dead_code)]

pub const DEFAULT_EXPLORATION_C: f64 = 1.414;
pub const DEFAULT_DECAY: f64 = 0.995;
const REWARD_CYCLE_SCALE: f64 = 1_000_000.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arm {
    Havoc = 0,
    NeuralSaliency = 1,
}

impl Arm {
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }
}

#[derive(Debug, Clone)]
pub struct Ucb1Bandit {
    pulls: [u64; 2],
    total_reward: [f64; 2],
    total_cycles: [u64; 2],
    decayed_edges: [f64; 2],
    decayed_cycles: [f64; 2],
    total_pulls: u64,
    c: f64,
    decay: f64,
}

impl Default for Ucb1Bandit {
    fn default() -> Self {
        Self::new(DEFAULT_EXPLORATION_C)
    }
}

impl Ucb1Bandit {
    pub fn new(c: f64) -> Self {
        Self::with_decay(c, DEFAULT_DECAY)
    }

    pub fn with_decay(c: f64, decay: f64) -> Self {
        Self {
            pulls: [0; 2],
            total_reward: [0.0; 2],
            total_cycles: [0; 2],
            decayed_edges: [0.0; 2],
            decayed_cycles: [0.0; 2],
            total_pulls: 0,
            c,
            decay: decay.clamp(0.5, 1.0),
        }
    }

    /// Selects the next mutation arm using cost-aware UCB1, exploring each arm once first.
    pub fn select_arm(&self) -> Arm {
        if self.pulls[Arm::Havoc.index()] == 0 {
            return Arm::Havoc;
        }
        if self.pulls[Arm::NeuralSaliency.index()] == 0 {
            return Arm::NeuralSaliency;
        }

        let havoc_score = self.ucb1_score(Arm::Havoc);
        let neural_score = self.ucb1_score(Arm::NeuralSaliency);

        if neural_score > havoc_score {
            Arm::NeuralSaliency
        } else {
            Arm::Havoc
        }
    }

    /// Updates arm statistics using true elapsed cycles (target execution + any ONNX inference).
    pub fn update(&mut self, arm: Arm, new_edges: u32, exec_cycles: u64) {
        let idx = arm.index();
        let cycles = exec_cycles.max(1);
        let reward = (new_edges as f64) / (cycles as f64) * REWARD_CYCLE_SCALE;

        self.pulls[idx] += 1;
        self.total_pulls += 1;
        self.total_reward[idx] += reward;
        self.total_cycles[idx] = self.total_cycles[idx].saturating_add(cycles);

        self.decayed_edges[idx] = self.decayed_edges[idx] * self.decay + f64::from(new_edges);
        self.decayed_cycles[idx] = self.decayed_cycles[idx] * self.decay + (cycles as f64);
    }

    pub fn pulls(&self, arm: Arm) -> u64 {
        self.pulls[arm.index()]
    }

    pub fn total_pulls(&self) -> u64 {
        self.total_pulls
    }

    pub fn total_cycles(&self, arm: Arm) -> u64 {
        self.total_cycles[arm.index()]
    }

    pub fn total_reward(&self, arm: Arm) -> f64 {
        self.total_reward[arm.index()]
    }

    pub fn mean_reward(&self, arm: Arm) -> f64 {
        let count = self.pulls[arm.index()];
        if count == 0 {
            0.0
        } else {
            self.total_reward[arm.index()] / (count as f64)
        }
    }

    /// Cost-aware UCB1 score:
    /// - Exploitation uses decayed edges per million cycles (`decayed_edges / decayed_cycles * 1e6`).
    /// - Exploration scales effective pulls by relative average cycle cost so a slower arm
    ///   cannot monopolize wall-clock time during coverage stalls.
    fn ucb1_score(&self, arm: Arm) -> f64 {
        let idx = arm.index();
        let avg_cost_0 = (self.total_cycles[0] as f64) / (self.pulls[0].max(1) as f64);
        let avg_cost_1 = (self.total_cycles[1] as f64) / (self.pulls[1].max(1) as f64);
        let min_avg_cost = avg_cost_0.min(avg_cost_1).max(1.0);

        let eff_0 = (self.pulls[0] as f64) * (avg_cost_0 / min_avg_cost).max(1.0);
        let eff_1 = (self.pulls[1] as f64) * (avg_cost_1 / min_avg_cost).max(1.0);
        let eff_total = (eff_0 + eff_1).max(1.0);
        let eff_arm = if idx == 0 { eff_0 } else { eff_1 }.max(1.0);

        let exploit =
            (self.decayed_edges[idx] / self.decayed_cycles[idx].max(1.0)) * REWARD_CYCLE_SCALE;
        let explore = self.c * (eff_total.ln().max(0.0) / eff_arm).sqrt();
        exploit + explore
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_initial_exploration() {
        let mut bandit = Ucb1Bandit::default();

        let first = bandit.select_arm();
        assert_eq!(first, Arm::Havoc);
        bandit.update(first, 1, 500_000);

        let second = bandit.select_arm();
        assert_eq!(second, Arm::NeuralSaliency);
        bandit.update(second, 1, 500_000);

        assert_eq!(bandit.pulls(Arm::Havoc), 1);
        assert_eq!(bandit.pulls(Arm::NeuralSaliency), 1);
        assert_eq!(bandit.total_pulls(), 2);
    }

    #[test]
    fn test_stall_shifts_to_neural() {
        let mut bandit = Ucb1Bandit::default();

        for _ in 0..100 {
            let arm = bandit.select_arm();
            match arm {
                Arm::Havoc => bandit.update(arm, 0, 500_000),
                Arm::NeuralSaliency => bandit.update(arm, 2, 500_000),
            }
        }

        let neural_pulls = bandit.pulls(Arm::NeuralSaliency);
        assert_eq!(bandit.total_pulls(), 100);
        assert!(
            neural_pulls > 75,
            "expected NeuralSaliency to receive > 75% of pulls during Havoc stall, got {neural_pulls}/100"
        );
    }

    #[test]
    fn test_zero_cycles_safe() {
        let mut bandit = Ucb1Bandit::default();

        bandit.update(Arm::Havoc, 1, 0);
        let reward = bandit.total_reward(Arm::Havoc);
        assert!(reward.is_finite(), "reward should be finite, got {reward}");
        assert!(!reward.is_nan());

        let next = bandit.select_arm();
        assert_eq!(next, Arm::NeuralSaliency);
        bandit.update(Arm::NeuralSaliency, 0, 0);

        let havoc_score = bandit.ucb1_score(Arm::Havoc);
        let neural_score = bandit.ucb1_score(Arm::NeuralSaliency);
        assert!(havoc_score.is_finite());
        assert!(neural_score.is_finite());
        assert_eq!(bandit.select_arm(), Arm::Havoc);
    }

    #[test]
    fn test_cost_aware_stall_prevents_slow_arm_starvation() {
        let mut bandit = Ucb1Bandit::default();

        // Simulate a 20x slower arm during a full coverage stall (0 edges on both arms).
        for _ in 0..200 {
            let arm = bandit.select_arm();
            match arm {
                Arm::Havoc => bandit.update(arm, 0, 500_000),
                Arm::NeuralSaliency => bandit.update(arm, 0, 10_000_000),
            }
        }

        let havoc_pulls = bandit.pulls(Arm::Havoc);
        let neural_pulls = bandit.pulls(Arm::NeuralSaliency);
        assert!(
            havoc_pulls > 170,
            "expected fast arm to retain > 170/200 pulls under 20x cost asymmetry, got havoc={havoc_pulls}, neural={neural_pulls}"
        );
        assert!(
            neural_pulls >= 5,
            "expected slow arm to still receive periodic exploration pulls, got {neural_pulls}"
        );
    }

    #[test]
    fn test_decay_adapts_after_phase_shift() {
        let mut bandit = Ucb1Bandit::with_decay(DEFAULT_EXPLORATION_C, 0.90);

        // Phase 1: Havoc gets early easy edges.
        for _ in 0..20 {
            bandit.update(Arm::Havoc, 5, 500_000);
        }
        bandit.update(Arm::NeuralSaliency, 0, 500_000);

        // Phase 2: Havoc stalls completely while Neural starts finding new edges.
        for _ in 0..80 {
            bandit.update(Arm::Havoc, 0, 500_000);
        }
        for _ in 0..10 {
            bandit.update(Arm::NeuralSaliency, 2, 500_000);
        }

        assert_eq!(bandit.select_arm(), Arm::NeuralSaliency);
    }
}
