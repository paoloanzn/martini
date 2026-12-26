<p align="center"><strong>Martini</strong> is an high-peformance compatibility framework for Xbox games.
<p align="center">
  <img src="assets/thumb.png" alt="Martini splash" width="60%" />
</p>
<br>
Martini is currently developing a custom Metal GPU compiler for Xbox shaders.
<br>

## Play and profile

```sh
./play.sh                 # Free roam (default)
./play.sh post-prologue   # Early open world
./play.sh story           # Normal WinMac saves
./play.sh bench           # Timed free-roam run on a disposable save copy
```

The first two modes use separate, persistent copies of your saves under `~/Library/Application Support/Martini/profiles/<profile>/7952987A/saves/`. Install the `saves` folder from the corresponding archive there, keeping the numbered user folder directly inside `saves`. Save data is not included in the repository. The launcher selects a profile, not a particular slot; use Load Game if needed.

You can pass the game executable path after the profile. All modes enable DualSense and [live profiling](compiler/README.md#profile-guided-runs). The benchmark advances the menu automatically and stops after the measurement window.
