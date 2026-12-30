//! Offline-safe adapter update command stub (reserved for NeuroFuzz v2.0).
//!
//! Security policy (`docs/SPEC.md` Section 6 & `docs/DECISIONS.md` ADR-010):
//! - NeuroFuzz v1.0 operates 100% offline with zero telemetry or outbound network calls.
//! - Brain 1 (The Reflex) trains and updates strictly locally per target binary.
//! - Versioned Brain 2 LoRA adapter downloads will be introduced manually in v2.0.

/// Returns the offline-safe status notice displayed by `neurofuzz update`.
pub fn offline_notice() -> &'static str {
    concat!(
        "NeuroFuzz v1.0 runs 100% offline by default (zero network calls or telemetry).\n",
        "Brain 1 (The Reflex) trains and updates locally per target binary from warm-up data.\n",
        "Manual, versioned Brain 2 LoRA adapter downloads are reserved for v2.0.\n",
        "No network request was made."
    )
}

/// Executes the offline-safe `update` subcommand and returns exit code `0`.
pub fn run_update() -> i32 {
    println!("{}", offline_notice());
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_update_stub_is_offline_and_succeeds() {
        let msg = offline_notice();
        assert!(msg.contains("100% offline"));
        assert!(msg.contains("v2.0"));
        assert_eq!(run_update(), 0);
    }
}
