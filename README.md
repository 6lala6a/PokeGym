# PokeGym: Mastering Long-Horizon, Open-World 3D Games via Graph-Guided Multimodal Evolution

<p align="center"><a href="https://arxiv.org/abs/2604.08340">arXiv</a></p>

![PokeGym framework](docs/images/pokegym.png)

- **PokeGym** is a benchmark of **114 long-horizon tasks** built on the 3D
  open-world game **Pokémon Legends: Z-A**. Agents act purely from visual
  observations, without access to game states, and are evaluated on their
  ability to improve their configuration across consecutive episodes of the
  same task.
- **GraphEvo** is the graph-guided multimodal evolution method that runs on
  top of the benchmark. It evolves strategy/macro/visual candidate
  configurations, trains a cross-modal graph predictor, and selects
  candidates with MC-dropout uncertainty scoring.

![GraphEvo method overview](docs/images/framework.png)

## Repository structure

| Path | Contents |
|---|---|
| `src/` | Emulator source. GraphEvo integration: `src/Ryujinx/Program.cs` (agent loop)
| `method/` | GraphEvo Python package: `graphevo-evolve`, `graphevo-train`, `graphevo-predict` |
| `configs/` | Example task catalog ([`tasks.example.json`](configs/tasks.example.json)) |
| `tools/` | Evaluator-side memory scanning tools ([README](tools/PokeGym-Scanner/README.md)) |
| `assets/`, `distribution/`, `.github/` | Localization data, packaging scripts/legal notices, CI workflows |

## Quick start

### 1. Build the emulator

Requires the .NET SDK pinned in [`global.json`](global.json); platform setup
details in [`COMPILING.md`](COMPILING.md).

```bash
dotnet build Ryujinx.sln -c Release
```

### 2. Install the GraphEvo package

Requires Python 3.10+.

```bash
python -m venv .venv
# Activate .venv using the command for your OS
python -m pip install -e method
```

### 3. Configure the runtime

Set the environment variables from [`.env.example`](.env.example) before
launching the emulator, with the repository root as the working directory:

- `GRAPH_EVO_API_KEY` / `GRAPH_EVO_BASE_URL` / `GRAPH_EVO_MODEL` — an
  OpenAI-compatible endpoint, required for online agent mode.
- `GRAPH_EVO_MODE` — `graphevo` (default), `zero-shot`, or `iteration`.
  The evolved modes also need `RYU_ITERATION=N` and a score JSON
  (`GRAPH_EVO_SCORES`).
- `GRAPH_EVO_TASK_CATALOG` + `RYU_TASK_ID` — your task catalog and
  task ID. Set `GRAPH_EVO_USE_EXAMPLE_TASKS=1` to run the two embedded
  examples from `configs/tasks.example.json` instead.

### 4. Run the method pipeline

```bash
# 1. Generate candidates from rollout histories in Log/{task}/SRC/;
graphevo-evolve --task-name Task_1 --task-description "..." \
    --source-model SRC --target-model DST --iteration 1

# 2. Train the graph predictor on the embedding cache
graphevo-train --embeddings data/cache.pt --encoder siglip2 --image-encoder siglip2 \
    --siglip2-weights siglip2_b16_naflex.npz --siglip2-tokenizer siglip_tokenizer.json \
    --checkpoint checkpoints/graphevo.pt

# 3. Score candidates; the runtime reads best_idx from the output JSON
graphevo-predict --embeddings data/cache.pt --encoder siglip2 --image-encoder siglip2 \
    --siglip2-weights siglip2_b16_naflex.npz --siglip2-tokenizer siglip_tokenizer.json \
    --checkpoint checkpoints/graphevo.pt --output results/graphevo_scores.json
```
