# Offline GPU compiler

Keep transformations bit-exact and fall back to WinMac when unproven.

- [ ] Verify SSA reads and predecessor-specific phi values across the compute corpus (`make coverage`).
- [ ] Export instruction SSA, guards and bindings; lower general branches, loops and parallel phi assignments.
- [ ] Extend exact ALU, texture, Wave32/64, LDS, barrier and atomic support; cover other shader stages.
- [ ] Lower dynamic descriptors and title memory; benchmark compact page tables including host updates.
- [ ] Prove resource ownership and dependencies before fusing image passes.
- [ ] Expand interpreter and converter differential tests; validate cached tuning decisions on reuse.
- [ ] Probe Apple GPU occupancy, memory traffic and persistent dispatch; keep private features opt-in.
- [ ] After live testing is authorized: capture the 38-dispatch group, attribute costs and measure real FPS with frame generation off.
