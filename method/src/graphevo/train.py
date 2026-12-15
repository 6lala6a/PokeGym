"""Train a GraphEvo graph predictor from cached embeddings."""

from __future__ import annotations

import argparse
import copy
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch_geometric.loader import DataLoader

from .data import add_encoder_arguments, build_encoders, graphs_from_samples, load_embedding_cache
from .graph import EDGE_TYPES, CrossModalGATPredictor


def train(args: argparse.Namespace) -> dict:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    samples = load_embedding_cache(args.embeddings)
    text_encoder, image_encoder = build_encoders(args)
    graphs = graphs_from_samples(samples, args.edge_types, args.add_self_loops,
                                 text_encoder=text_encoder, image_encoder=image_encoder)
    loader = DataLoader(graphs, batch_size=args.batch_size, shuffle=True)
    embedding_dim = int(graphs[0].x.shape[-1])
    model_config = {
        "embedding_dim": embedding_dim, "hidden_dim": args.hidden_dim,
        "num_gnn_layers": args.layers, "num_heads": args.heads,
        "dropout": args.dropout, "use_sigmoid": True,
    }
    model = CrossModalGATPredictor(**model_config).to(device)
    if args.init_checkpoint:
        # Trusted local checkpoint only. Architecture must match this run's CLI config.
        initial = torch.load(Path(args.init_checkpoint), map_location=device, weights_only=False)
        if initial.get("config") != model_config:
            raise ValueError("Initial checkpoint architecture does not match current model settings")
        model.load_state_dict(initial["model_state_dict"])
        print(f"warm-start checkpoint={args.init_checkpoint}")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.MSELoss()
    best_loss = float("inf")
    best_state = None
    patience_left = args.patience

    print(f"device={device} samples={len(graphs)} edges={','.join(args.edge_types) or 'none'} self_loops={args.add_self_loops}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        seen = 0
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            loss = loss_fn(prediction, batch.y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * batch.num_graphs
            seen += batch.num_graphs
        epoch_loss = loss_sum / max(1, seen)
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_left = args.patience
        else:
            patience_left -= 1
        if epoch == 1 or epoch % 10 == 0:
            print(f"epoch={epoch:03d} train_mse={epoch_loss:.6f} best={best_loss:.6f}")
        if patience_left <= 0:
            print(f"early stop at epoch {epoch}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    checkpoint = {
        "format_version": 1,
        "model_state_dict": model.state_dict(),
        "config": {
            "embedding_dim": embedding_dim, "hidden_dim": args.hidden_dim,
            "num_gnn_layers": args.layers, "num_heads": args.heads,
            "dropout": args.dropout, "use_sigmoid": True,
        },
        "best_train_mse": best_loss,
        "edges": list(args.edge_types),
        "add_self_loops": args.add_self_loops,
        "seed": args.seed,
        "training_samples": len(graphs),
        "embeddings": str(args.embeddings),
    }
    output = Path(args.checkpoint)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output)
    print(f"checkpoint={output}")
    return checkpoint


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", required=True,
                        help="Trusted local cache (.pt) with vector or raw-text samples")
    parser.add_argument("--checkpoint", default="checkpoints/graphevo.pt")
    parser.add_argument("--init-checkpoint", default=None,
                        help="Optional trusted checkpoint to warm-start an incremental update")
    parser.add_argument("--edge-types", nargs="*", choices=EDGE_TYPES, default=list(EDGE_TYPES))
    parser.add_argument("--add-self-loops", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    add_encoder_arguments(parser)
    return parser


def main() -> None:
    train(build_parser().parse_args())


if __name__ == "__main__":
    main()
