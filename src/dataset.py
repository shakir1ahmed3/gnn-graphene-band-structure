import numpy as np
import torch
from torch_geometric.data import Data
from tqdm import tqdm


class GrapheneDatasetGenerator:
    """Generates strained graphene crystal graphs and tight-binding band structures."""

    def __init__(
        self,
        num_samples: int = 1000,
        strain_range: float = 0.05,
        n_points_segment: int = 50,
        seed: int | None = 42,
    ):
        self.num_samples = num_samples
        self.strain_range = strain_range
        self.n_points_segment = n_points_segment
        self.rng = np.random.default_rng(seed)

        # Graphene tight-binding and lattice constants (Angstroms, eV)
        self.d0 = 1.42
        self.a0 = self.d0 * np.sqrt(3)
        self.t0 = -2.7
        self.beta = 3.37
        self.a1_orig = np.array([self.a0, 0.0])
        self.a2_orig = np.array([self.a0 / 2, self.a0 * np.sqrt(3) / 2])

    def generate_strain_tensor(self) -> np.ndarray:
        e11 = self.rng.uniform(-self.strain_range, self.strain_range)
        e22 = self.rng.uniform(-self.strain_range, self.strain_range)
        e12 = self.rng.uniform(-self.strain_range / 2, self.strain_range / 2)
        return np.array([[e11, e12], [e12, e22]])

    def apply_strain_to_lattice(self, strain_tensor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        strain_matrix = np.eye(2) + strain_tensor
        return strain_matrix @ self.a1_orig, strain_matrix @ self.a2_orig

    def compute_reciprocal_vectors(self, a1: np.ndarray, a2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        area = np.abs(np.cross(a1, a2))
        b1 = 2 * np.pi * np.array([a2[1], -a2[0]]) / area
        b2 = 2 * np.pi * np.array([-a1[1], a1[0]]) / area
        return b1, b2

    def get_atom_positions(self, a1: np.ndarray, a2: np.ndarray) -> np.ndarray:
        basis_frac = np.array([[0.0, 0.0], [1 / 3, 1 / 3]])
        positions = np.array([
            basis_frac[0, 0] * a1 + basis_frac[0, 1] * a2,
            basis_frac[1, 0] * a1 + basis_frac[1, 1] * a2,
        ])
        displacements = self.rng.normal(0.0, 0.01, size=(2, 2))
        return positions + displacements

    def _compute_bonding_info(self, positions: np.ndarray, a1: np.ndarray, a2: np.ndarray):
        """Computes nearest-neighbor bond vectors, distances, and periodic cell shifts."""
        pos_a, pos_b = positions[0], positions[1]
        shifts = [(0, 0), (-1, 0), (0, -1)]
        edge_info = []
        neighbor_vectors_a_to_b = []

        for sx, sy in shifts:
            lattice_jump = sx * a1 + sy * a2
            displacement_vec = (pos_b + lattice_jump) - pos_a
            distance = float(np.linalg.norm(displacement_vec))
            edge_info.append([distance, float(sx), float(sy)])
            neighbor_vectors_a_to_b.append((displacement_vec, distance))

        neighbor_vectors_b_to_a = [(-vec, dist) for vec, dist in neighbor_vectors_a_to_b]
        neighbor_dict = {0: neighbor_vectors_a_to_b, 1: neighbor_vectors_b_to_a}
        return edge_info, neighbor_dict

    def get_k_path(self, b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
        gamma = np.array([0.0, 0.0])
        k_point = np.array([2 / 3, 1 / 3])
        m_point = np.array([0.5, 0.5])
        path_points = [gamma, k_point, m_point, gamma]

        kpath = []
        for i in range(len(path_points) - 1):
            start, end = path_points[i], path_points[i + 1]
            num_points = self.n_points_segment + (1 if i < len(path_points) - 2 else 0)
            points_frac = np.linspace(start, end, num_points, endpoint=(i == len(path_points) - 2))
            for frac in points_frac:
                kpath.append(frac[0] * b1 + frac[1] * b2)
        return np.array(kpath)

    def compute_band_structure(self, k_path: np.ndarray, neighbor_dict: dict) -> np.ndarray:
        energies = []
        for k in k_path:
            h01 = np.sum([
                self.t0 * np.exp(-self.beta * (dist - self.d0) / self.d0) * np.exp(1j * np.dot(k, disp_vec))
                for disp_vec, dist in neighbor_dict[0]
            ])
            hamiltonian = np.array([[0, h01], [h01.conjugate(), 0]], dtype=np.complex128)
            energies.append(np.linalg.eigvalsh(hamiltonian))
        return np.array(energies).T

    def get_pristine_reference(self) -> tuple[np.ndarray, np.ndarray]:
        """Calculates the band structure for an unstrained, ideal graphene lattice."""
        a1, a2 = self.a1_orig, self.a2_orig
        basis_frac = np.array([[0.0, 0.0], [1 / 3, 1 / 3]])
        positions = np.array([
            basis_frac[0, 0] * a1 + basis_frac[0, 1] * a2,
            basis_frac[1, 0] * a1 + basis_frac[1, 1] * a2,
        ])
        _, neighbor_dict = self._compute_bonding_info(positions, a1, a2)
        b1, b2 = self.compute_reciprocal_vectors(a1, a2)
        k_path = self.get_k_path(b1, b2)
        bands = self.compute_band_structure(k_path, neighbor_dict)
        return k_path, bands

    def convert_to_pyg_data(
        self,
        positions: np.ndarray,
        edge_info: list,
        band_structure: np.ndarray,
        a1: np.ndarray,
        a2: np.ndarray,
    ) -> Data:
        x = torch.tensor(
            [
                [positions[0, 0], positions[0, 1], 6.0],
                [positions[1, 0], positions[1, 1], 6.0],
            ],
            dtype=torch.float,
        )
        edge_index = torch.tensor(
            [[0, 1], [0, 1], [0, 1], [1, 0], [1, 0], [1, 0]],
            dtype=torch.long,
        ).t().contiguous()
        attr_forward = [[dist, sx, sy] for dist, sx, sy in edge_info]
        attr_backward = [[dist, -sx, -sy] for dist, sx, sy in edge_info]
        edge_attr = torch.tensor(attr_forward + attr_backward, dtype=torch.float)
        # Keep shape (1, 4) so PyG DataLoader stacks u as (batch_size, 4)
        global_features = torch.tensor([*a1, *a2], dtype=torch.float).unsqueeze(0)
        y = torch.tensor(band_structure.flatten(), dtype=torch.float)
        return Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y=y,
            u=global_features,
            pos=x[:, :2],
        )

    def generate_dataset(self) -> list[Data]:
        dataset = []
        for _ in tqdm(range(self.num_samples), desc="Generating Graphene Samples"):
            strain_tensor = self.generate_strain_tensor()
            a1, a2 = self.apply_strain_to_lattice(strain_tensor)
            positions = self.get_atom_positions(a1, a2)
            edge_info, neighbor_dict = self._compute_bonding_info(positions, a1, a2)
            if not all(1.2 < info[0] < 1.7 for info in edge_info):
                continue
            b1, b2 = self.compute_reciprocal_vectors(a1, a2)
            k_path = self.get_k_path(b1, b2)
            band_structure = self.compute_band_structure(k_path, neighbor_dict)
            dataset.append(self.convert_to_pyg_data(positions, edge_info, band_structure, a1, a2))
        return dataset

    def save_dataset(self, dataset: list[Data], filename: str = "graphene_dataset.pt") -> None:
        if not dataset:
            print("Warning: Dataset is empty. Nothing to save.")
            return
        torch.save(dataset, filename)
        print(f"Dataset saved to {filename} with {len(dataset)} samples")
