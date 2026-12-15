"""Score cached candidates with a trained GraphEvo predictor."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .data import (add_encoder_arguments, build_encoders, graphs_from_samples,
                   load_embedding_cache)
from .graph import EDGE_TYPES, CrossModalGATPredictor


def predict(args: argparse.Namespace) -> dict:
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    # Only load checkpoints and caches produced by this project or another trusted source.
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = checkpoint["config"]
    model = CrossModalGATPredictor(**config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    samples = load_embedding_cache(args.embeddings)
    edge_types = args.edge_types if args.edge_types is not None else checkpoint.get("edges", EDGE_TYPES)
    add_self_loops = args.add_self_loops if args.add_self_loops is not None else checkpoint.get("add_self_loops", False)
    text_encoder, image_encoder = build_encoders(args)
    graphs = graphs_from_samples(samples, edge_types, add_self_loops,
                                 text_encoder=text_encoder, image_encoder=image_encoder)
    grouped: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))

    for graph in tqdm(graphs, desc="Scoring configurations"):
        graph = graph.to(device)
        draws = model.mc_dropout_predict(
            graph.x, graph.edge_index, graph.edge_attr, samples=args.mc_samples
        ).flatten().cpu().numpy()
        mu = float(draws.mean())
        sigma = float(draws.std(ddof=1))
        source = str(graph.source)
        grouped[str(graph.task_name)][source].append({
            "iteration": source,
            "idx": int(graph.config_idx),
            "mu": round(mu, 6),
            "sigma": round(sigma, 6),
            "score": round(mu + args.lambda_score * sigma, 6),
        })

    results = {}
    for task, sources in grouped.items():
        per_iteration = {}
        for source, configs in sources.items():
            best = max(configs, key=lambda item: item["score"])
            per_iteration[source] = {
                "configs": configs,
                "best_idx": best["idx"],
                "best_score": best["score"],
            }
        results[task] = {
            "per_iteration": per_iteration,
        }

    output = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "method": "GraphEvo",
        "checkpoint": str(args.checkpoint),
        "embeddings": str(args.embeddings),
        "mc_samples": args.mc_samples,
        "lambda_score": args.lambda_score,
        "edges": list(edge_types),
        "add_self_loops": add_self_loops,
        "num_tasks": len(results),
        "results": results,
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(results)} task results to {path}")
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="results/graphevo_scores.json")
    parser.add_argument("--mc-samples", type=int, default=10,
                        help="MC-Dropout forward passes (paper: T=10)")
    parser.add_argument("--lambda-score", type=float, default=1.0)
    parser.add_argument("--edge-types", nargs="*", choices=EDGE_TYPES, default=None)
    parser.add_argument("--add-self-loops", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--device", default=None)
    add_encoder_arguments(parser)
    return parser


def main() -> None:
    predict(build_parser().parse_args())


if __name__ == "__main__":
    main()
