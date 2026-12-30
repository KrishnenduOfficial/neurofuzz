#![allow(dead_code)]

pub const DEFAULT_EXPLORATION_C: f64 = 1.414;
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
    total_pulls: u64,
    c: f64,
}

impl Default for Ucb1Bandit {
    fn default() -> Self {
        Self::new(DEFAULT_EXPLORATION_C)
    }
}

impl Ucb1Bandit {
    pub fn new(c: f64) -> Self {
        Self {
            pulls: [0; 2],
            total_reward: [0.0; 2],
            total_pulls: 0,
            c,
        }
    }

    /// Selects the next mutation arm using UCB1, ensuring each arm is explored once first.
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

    /// Updates arm statistics with normalized reward = `(new_edges / max(exec_cycles, 1)) * 1e6`.
    pub fn update(&mut self, arm: Arm, new_edges: u32, exec_cycles: u64) {
        let idx = arm.index();
        let reward = (new_edges as f64) / (exec_cycles.max(1) as f64) * REWARD_CYCLE_SCALE;
        self.pulls[idx] += 1;
        self.total_pulls += 1;
        self.total_reward[idx] += reward;
    }

    pub fn pulls(&self, arm: Arm) -> u64 {
        self.pulls[arm.index()]
    }

    pub fn total_pulls(&self) -> u64 {
        self.total_pulls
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

    fn ucb1_score(&self, arm: Arm) -> f64 {
        let idx = arm.index();
        let count = self.pulls[idx] as f64;
        let mean = self.total_reward[idx] / count;
        let explore = self.c * ((self.total_pulls as f64).ln() / count).sqrt();
        mean + explore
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
}
