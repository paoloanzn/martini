# Offline GPU compiler

Keep transformations bit-exact and fall back to WinMac when unproven.

- [ ] Export decoded modifiers, lane guards and bindings; lower general branches, loops and parallel phi assignments.
- [ ] Extend exact ALU, texture, Wave32/64, LDS, barrier and atomic support; cover other shader stages.
- [ ] Lower dynamic descriptors and title memory; validate compact tables against WinMac mirror semantics.
- [ ] Extend whole-texture fusion to subresources, aliases and multi-output passes.
- [ ] Expand interpreter and converter differential tests; validate cached tuning decisions on reuse.
- [ ] Probe Apple GPU occupancy and memory traffic beyond synthetic page walks; keep private features opt-in.
- [ ] After live testing is authorized: capture the 38-dispatch group, attribute costs and measure real FPS with frame generation off.
