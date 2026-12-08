# Starter validation — 2026-10-27

Environment: macOS arm64, Python 3.12.11, MuJoCo 3.15.0, Gymnasium 1.4.0,
NumPy 2.5.4. Optional RL smoke: Torch 2.14.1, stable-baselines3 2.9.0.

- Fresh sim installation succeeded; curated suite: 423 passed, 284 subtests passed.
- Native controller built from included firmware headers with C++17.
- Physics adapter: synthetic 100 Hz simulation / 250 Hz magnetic-step acceptance,
  repeated/late sample rejection with latched faults, reset, missing-build failure.
- Damping starter: 500 simulation inputs and 500 replay inputs.
- Physics: 2,500 simulation and replay inputs. Preserved working and 1m actors:
  2,500 simulation inputs each. No null actions or environment faults.
- All 18 runtime hashes matched for each preserved actor; 175 source and 23
  firmware files were byte-identical to the source checkout.
- Short controlled-swing-v3 training completed 1,024 steps, saved/reloaded
  checkpoints at steps 0 and 1,024, and passed numeric emission parity for 40
  actions (maximum discrepancy 3.9853e-8 m/s²). The selector reported zero of
  four hanging successes, selected best development step 0, and left
  qualified_for_controlled_swing=false and deployment_candidate=false.
- Newly exported development actor loaded, simulated 500 steps and replayed 500
  inputs. Export is a pipeline smoke test, not an effective trained controller.

Raw smoke outputs remain ignored under runs/. Commands and rollout performance
are in [SDK_QUICKSTART.md](SDK_QUICKSTART.md). No physical hardware motion,
firmware flash, remote submission or graphical window was used.

## Published checkout verification

The initial public commit also passed the Linux/Python 3.11 offline workflow:
[GitHub Actions run](https://github.com/rbafna6507/cartpole_v3/actions/runs/40536459189).
A separate fresh clone of the public repository installed successfully on macOS
with Python 3.11.7 and `uv sync --locked --extra sim`. Neither check depends on
the original v2 environment. The production portal was checked after deployment
and contains the new developer quick-start link.


## SDK 0.2.1 timing update — 8 December 2026

- Isolated Python 3.12.14 environment, locked dependencies: 462 tests and 284
  subtests passed. Coverage includes actual 100 Hz portal cadence, explicitly
  configured faster inputs, jitter/skips, bad gaps and sequence order, reset IPC,
  legacy/v2 recording roundtrips, simulation/replay, and native controller code.
- Both shipped actors were explicitly rebound after verifying the original
  source checkout. All weights and non-binding fields are unchanged. Independent
  original/new SDK processes produced exactly identical outputs for 2,000 inputs
  per actor across hardware and simulation channel mappings.
- The hardware client, protocol and parameter access now match the production
  Jetson SDK. The inference binding includes both rail-state helpers (20 files
  total), so exported actors can target the installed runtime. Source-hash
  enforcement remains strict. [Migration receipts](runtime-rebind-0.2.1.json).
- Motor-free Jetson sandbox tests passed 1,000 generated-policy actions per SDK
  installation, with 10 ms inputs and ±1 ms timing variation. Each then stopped
  on an excessive gap and delivered its explicit stop reason. All 20 inference
  hashes matched for both actors against both installations.
- Those sandbox checks used ordinary scheduling and a 200 ms test response
  budget. They verify compatibility, not the production 10 ms realtime deadline.
  The production guards and stopped RR10 qualification remain unchanged.
- The selected production learned-controller capsule, firmware, controller gains
  and model weights were unchanged. This update did not move the hardware or
  establish new physical controller performance. The simulation profile remains
  the documented October profile, not a new MA3 characterization.

The final update also covers the observed acceleration-contract failure: reset
metadata and sandbox admission use the lower prepared executor limit, and direct
`Rig.step` rejects a 10.3205 m/s² request against a 10 m/s² executor before any
transport write. Rail metadata roundtrips, invalid geometry rejection and legacy
timing-metadata compatibility are covered.
