# Sample-cache format

The training and scoring commands consume a trusted PyTorch `.pt` file
containing a list of mappings. Each sample represents one task/configuration
pair and carries the base fields:

```python
{
    "task_name": "Task_1",
    "config_idx": 2,
    "source": "Iteration_3",        # optional grouping key; defaults to "unknown"
    "score": 0.42,

    # Variant A: precomputed vectors
    "E_L": numpy.ndarray(shape=(768,)),
    "E_v_list": [numpy.ndarray(shape=(768,)), ...],
    "E_a_list": [numpy.ndarray(shape=(768,)), ...],

    # Variant B: raw inputs, encoded during graph construction
    "L_text": "1. Prioritize collision-safe lane selection ...",
    "V_frames": [<HWC uint8 array of the enhanced frame>, ...],
    "A_texts": ["Escape when stuck against a wall by backing up twice and turning right.", ...],
}
```

`E_L` / `L_text` is the language/strategy modality, `E_a_list` / `A_texts`
the action-macro modality, and the visual-view modality comes from `E_v_list`
or, for raw samples, per-view frame images (`V_frames`, enhanced with the
view's ops at cache-build time). All vectors for a sample must have the same
dimension. The number of visual and action nodes may vary by configuration.

Raw-text samples are encoded by `graphs_from_samples` while the graph is
built; select the encoder on the train/predict command line:

- `--encoder siglip2` uses the local SigLIP2 B/16 NaFlex towers (paper
  section 4.2): a torch reimplementation that loads the official big_vision
  checkpoint and the Gemma tokenizer and produces 768-dim L2-normalized
  embeddings in the unified cross-modal space. Weights are not bundled;
  download `siglip2_b16_naflex.npz` and `siglip_tokenizer.json` from the
  official Google release and pass `--siglip2-weights` / `--siglip2-tokenizer`
  (or set `SIGLIP2_WEIGHTS` / `SIGLIP2_TOKENIZER`).
- `--image-encoder siglip2` shares the same SigLIP2 core for the visual
  nodes. Any other `--image-encoder` value imports a pluggable
  `module:attribute` providing `encode(list[Path | np.ndarray])`.
- `--encoder api` embeds text through an OpenAI-compatible embeddings
  endpoint (`GRAPH_EVO_API_KEY`, `GRAPH_EVO_BASE_URL`, plus `--model` or
  `GRAPH_EVO_EMBED_MODEL`).

Vectors are L2-normalized during graph construction. Every selected
cross-modal edge is added in both directions and receives an edge attribute
equal to `(cosine_similarity + 1) / 2`. `source` should identify the
candidate round (for example, `Iteration_1`) so inference can group candidate
scores by round.

## Building a cache from evolved configurations

`graphevo.data` turns `graphevo-evolve` output folders into raw-text samples;
no separate conversion command is needed:

```python
import torch
from graphevo.data import samples_from_config_dir

samples = samples_from_config_dir(
    task_name="Task_1",
    config_dir="Log/Task_1/your-model/Iteration_1",   # strategies/macro_actions/visual_enhancements_{idx}.txt
    source="Iteration_1",
    history_dir="Log/Task_1/your-model_graphevo/Iteration_1",  # optional score labels
    # frames_dir="frames/Iteration_1",               # optional per-view frames
)
torch.save(samples, "results/embeddings_task1.pt")
```

## Rollout-history labels

`graphevo.data.score_history()` accepts per-step dictionaries containing `actions`, `TaskSuccess`, and `invalidActionCount`. Success is true if any entry has `TaskSuccess == 1`. Primitive non-movement actions are `rotateleft`, `rotateright`, `pressa`, `idle`, and `wait` (case-insensitive); empty actions do not move. Other primitive actions are movement.

Macros are classified recursively from their registered steps, not from their names: a macro is non-movement only when all its steps are non-movement (including an empty sequence). Any movement constituent makes it movement. `Task.Delay` steps count as `wait`. The runtime stores the resulting per-turn boolean in `HasMovement`; scoring uses this field when present, preserving the classification of the exact macro configuration used in that rollout.

An invalid move is a movement step whose `invalidActionCount` increases. A recovery requires the **next** step to itself be a movement step that does not increase the counter — i.e. it actually produces displacement or a map change; non-movement steps (rotations, interactions, waits) never count as a recovery.

## Output score JSON

`graphevo-predict` writes:

```json
{
  "method": "GraphEvo",
  "results": {
    "Task_1": {
      "per_iteration": {
        "Iteration_3": {
          "configs": [
            {"iteration": "Iteration_3", "idx": 1, "mu": 0.42, "sigma": 0.02, "score": 0.44}
          ],
          "best_idx": 1,
          "best_score": 0.44
        }
      }
    }
  }
}
```

Within each round, `best_idx` maximizes `mu + lambda * sigma`.
