# digimon

A GPU-accelerated agent-based simulation of a Digimon ecosystem, written in
PyTorch. The whole population lives in tensors, so a run can carry ~10 million
agents through hundreds of simulated months instead of a few thousand Python
objects. The original object-oriented CPU version is kept under `CPU/` as the
reference implementation.

## What it simulates

- **Population**: up to 10M agents sharing one world, split across islands.
- **Time**: monthly steps; each step runs a fixed pipeline of vectorised kernels.
- **Evolution**: Digiegg → Baby → Rookie → Champion → Ultimate → Mega, gated by
  age thresholds, stage-specific `data_size` thresholds, and (for Champion →
  Ultimate) a win streak.
- **Economy**: agents gain `data_size` by natural growth and by winning
  battles; a battle transfers data from the loser.
- **Behaviour**: hunger drives battles; agents only fight on the same island and
  mostly within their own stage, with a predator/prey bias toward weaker
  opponents. A spatial hash grid limits the search window per tick.
- **Death and birth**: agents die of old age or accumulated losses; Champions
  and above leave a Digiegg, and natural spawning adds more based on the data
  available in the world.

All tunables (device, world size, growth rates, hunger quantisation, battle
rules, grid cell size) live in `config.py`.

## Repository layout

| Path | Role |
|---|---|
| `simulation.py` | entry point |
| `config.py` | every tunable: GPU device, world, growth, battle, grid |
| `digiworld.py` | world loop, islands, step orchestration |
| `simulation_state.py` | tensor state container (one column per attribute) |
| `initialization_kernels.py` | spawning the initial population |
| `aging_kernels.py` | aging, lifespan, death by age |
| `evolution_kernels.py` | stage transitions and stat growth |
| `battle_kernels.py` | hunger-driven battles, streaks, predation |
| `natural_spawning_kernel.py` | Digiegg spawning from world data |
| `CPU/` | original CPU / multiprocessing version (reference) |
| `logs0/` | early run notes (`Run1.txt`, `Run2.txt`) and plots |
| `System summary.md` | design briefing: rules, formulas, intent |

## Requirements

- Python 3.10+
- An NVIDIA GPU with a CUDA 12.8 capable driver for the GPU path
  (the CPU path needs no GPU)

```bash
python -m venv venv
venv/Scripts/python -m pip install -r requirements.txt   # Windows
# source venv/bin/activate && pip install -r requirements.txt   # Linux/macOS
```

The project depends on `numpy` and `torch` only. `requirements.txt` pins the
author's tested versions; for a CPU-only setup read the comments at its top.

## Run

```bash
python simulation.py
```

Start with a smaller `WORLD['initial_population']` in `config.py` — 400,000 is
the default and already needs a mid-range card. Set
`GPU_SETTINGS['DEVICE'] = 'cpu'` to run without CUDA.

## Using the simulation for videos and art

You are welcome to run this, record it, and publish videos, GIFs and
screenshots — that is one of the reasons it is public. Two conditions:

1. **Credit it**: link back to this repository and name the author.
2. **Keep it non-commercial**: no monetised uploads, no paid content, no
   selling prints or assets made from it (see the license below).

## License

Released under the **[PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0)** —
see [LICENSE](LICENSE) for the full text.

In plain words:

- ✅ Free for personal use, hobbies, private study, research, experiments,
  education, and non-profit / public organisations.
- ✅ You may modify it and share your version, as long as the license and
  notices travel with it.
- ✅ You may publish videos and screenshots of it, if they are not monetised.
- ❌ No commercial use: no selling it, no paid products or services built on
  it, no monetised channels, no consultancy work deriving from it.
- ❌ Don't relicense it under more permissive terms.

Rendered output (videos, GIFs, screenshots) is additionally made available
under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), so it can
be shared and remixed non-commercially with attribution.

```text
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
Required Notice: Copyright (c) 2026 Yifei Zhang (https://github.com/HalloFei)
```

Commercial use, or a different license for your case? Open an issue and ask.

## Disclaimer

This is an independent, unofficial project. *Digimon* and the names of its
creatures and stages are trademarks of Bandai Namco. No game art, sprites,
sounds, or other assets are included in this repository — the simulation only
uses the concept to model evolution and competition. A license to this code is
not a license to the franchise.

## Contributing

Issues and pull requests are welcome. By contributing you agree your changes
are licensed under the same terms.

## Citation

If you use this in a video, article, or paper, a line like this is enough:

> Digimon GPU simulation by Yifei Zhang (HalloFei), https://github.com/HalloFei/digimon
