import argparse
import os
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import random_split
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from src.dataset import GrapheneDatasetGenerator
from src.model import BandPredictorGNN
from src.visualize import visualize_sample


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for batch in tqdm(loader, desc="Training", leave=False):
        batch = batch.to(device)
        optimizer.zero_grad()
        pred = model(batch)
        target = batch.y.view(pred.shape).to(torch.float32)
        loss = criterion(pred, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * batch.num_graphs
    return total_loss / len(loader.dataset)


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating", leave=False):
            batch = batch.to(device)
            pred = model(batch)
            target = batch.y.view(pred.shape).to(torch.float32)
            loss = criterion(pred, target)
            total_loss += loss.item() * batch.num_graphs
    return total_loss / len(loader.dataset)


def main():
    parser = argparse.ArgumentParser(description="Train BandPredictorGNN on strained graphene.")
    parser.add_argument("--dataset", type=str, default="data/graphene_dataset.pt")
    parser.add_argument("--num-samples", type=int, default=10000, help="Used if --dataset does not exist.")
    parser.add_argument("--strain-range", type=float, default=0.08)
    parser.add_argument("--n-points-segment", type=int, default=25)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=str, default="outputs/gcn_best_model.pt")
    parser.add_argument("--plot-dir", type=str, default="outputs/plots")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if os.path.exists(args.dataset):
        full_dataset = torch.load(args.dataset, weights_only=False)
        print(f"Loaded {len(full_dataset)} samples from {args.dataset}")
    else:
        print(f"Dataset not found at {args.dataset}; generating {args.num_samples} samples...")
        gen = GrapheneDatasetGenerator(
            num_samples=args.num_samples,
            strain_range=args.strain_range,
            n_points_segment=args.n_points_segment,
            seed=args.seed,
        )
        full_dataset = gen.generate_dataset()
        os.makedirs(os.path.dirname(args.dataset) or ".", exist_ok=True)
        gen.save_dataset(full_dataset, args.dataset)

    sample = full_dataset[0]
    generator = torch.Generator().manual_seed(args.seed)
    train_size = int(0.8 * len(full_dataset))
    val_size = int(0.1 * len(full_dataset))
    test_size = len(full_dataset) - train_size - val_size
    train_ds, val_ds, test_ds = random_split(full_dataset, [train_size, val_size, test_size], generator=generator)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)
    print(f"Split: Train={len(train_ds)}, Val={len(val_ds)}, Test={len(test_ds)}")

    model = BandPredictorGNN(
        node_in_features=sample.x.shape[1],
        edge_in_features=sample.edge_attr.shape[1],
        global_in_features=sample.u.shape[1],
        hidden_channels=args.hidden_channels,
        out_features=sample.y.shape[0],
    ).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min", factor=0.5, patience=10)

    os.makedirs(os.path.dirname(args.checkpoint) or ".", exist_ok=True)
    best_val_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        print(f"Epoch {epoch:03d} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), args.checkpoint)
            print(f"  -> Saved best model (val_loss={best_val_loss:.6f})")

    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    test_loss = evaluate(model, test_loader, criterion, device)
    print(f"\nFinal Test Loss (MSE): {test_loss:.6f}")

    if args.plot_dir:
        os.makedirs(args.plot_dir, exist_ok=True)
        model.eval()
        with torch.no_grad():
            for i in range(min(3, len(test_ds))):
                test_sample = test_ds[i]
                batch = next(iter(DataLoader([test_sample], batch_size=1))).to(device)
                pred_y = model(batch).cpu().flatten()

                pred_sample = test_sample.clone()
                pred_sample.y = pred_y
                ground = test_sample.cpu()
                visualize_sample(
                    pred_sample,
                    args.n_points_segment,
                    title=f"Test Sample {i + 1} - BandPredictorGNN",
                    bands_reference=ground.y.numpy().reshape(2, -1),
                    reference_label="Ground Truth",
                    sample_label="Predicted",
                    save_path=os.path.join(args.plot_dir, f"test_sample_{i + 1}.png"),
                )
                plt.close()


if __name__ == "__main__":
    main()
