import argparse
import os
import matplotlib.pyplot as plt

from src.dataset import GrapheneDatasetGenerator
from src.visualize import visualize_sample


def main():
    parser = argparse.ArgumentParser(description="Generate strained graphene PyG dataset.")
    parser.add_argument("--num-samples", type=int, default=10000)
    parser.add_argument("--strain-range", type=float, default=0.08)
    parser.add_argument("--n-points-segment", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="data/graphene_dataset.pt")
    parser.add_argument("--plot-sample", type=str, default=None, help="Optional path to save a sample plot.")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    generator = GrapheneDatasetGenerator(
        num_samples=args.num_samples,
        strain_range=args.strain_range,
        n_points_segment=args.n_points_segment,
        seed=args.seed,
    )
    k_path_pristine, bands_pristine = generator.get_pristine_reference()
    dataset = generator.generate_dataset()
    generator.save_dataset(dataset, args.output)

    if args.plot_sample and dataset:
        os.makedirs(os.path.dirname(args.plot_sample) or ".", exist_ok=True)
        visualize_sample(
            sample=dataset[0],
            n_points_segment=args.n_points_segment,
            title=f"Graphene Sample (up to {args.strain_range * 100:.0f}% strain)",
            bands_reference=bands_pristine,
            k_path_pristine=k_path_pristine,
            save_path=args.plot_sample,
        )
        plt.close()


if __name__ == "__main__":
    main()
