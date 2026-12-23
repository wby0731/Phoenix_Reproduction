import time
import typing as T

import numpy as np
import numpy.typing as npt
import torch


def batch_pairwise_distances(U: torch.Tensor, V: torch.Tensor):
    """Compute the pairwise distances between two batches of feature vectors.

    Args:
        U: Tensor of shape (M, D)
        V: Tensor of shape (N, D)

    Returns:
        Tensor: Distance matrix of shape (M, N)

    Throws:
        None
    """

    # 1. Compute the squared norms of each row
    # dim=1 indicates summation along the rows
    norm_u = torch.sum(torch.square(U), dim=1)
    norm_v = torch.sum(torch.square(V), dim=1)

    # 2. Convert norm_u to a column vector [M, 1] and norm_v to a row vector [1, N].
    norm_u = norm_u.view(-1, 1)
    norm_v = norm_v.view(1, -1)

    # 3. Compute the pairwise squared Euclidean distances.
    distance = norm_u - 2 * torch.matmul(U, V.t()) + norm_v

    # Handle small negative values caused by floating-point precision errors.
    distance = torch.clamp(distance, min=0.0)

    return distance


class DistanceBlock:
    """Calculate pairwise distances between two batches of feature vectors."""

    def __init__(
        self, num_features: int, device: str | torch.device = "cuda:0"
    ) -> None:
        self._num_features: int = num_features
        self._device: torch.device = torch.device(device if torch.cuda.is_available() else "cpu")

    def pairwise_distances(
        self,
        u: torch.Tensor | npt.NDArray[np.floating],
        v: torch.Tensor | npt.NDArray[np.floating],
    ):
        # make sure U, V are tensors
        if not isinstance(u, torch.Tensor):
            u = torch.as_tensor(u, dtype=torch.float32)

        if not isinstance(v, torch.Tensor):
            v = torch.as_tensor(v, dtype=torch.float32)

        u = u.to(self._device)
        v = v.to(self._device)

        # Compute
        with torch.no_grad():
            distance = batch_pairwise_distances(u, v)

        return distance.detach().cpu()

    @property
    def device(self):
        return self._device


class ManifoldEstimator:
    """Estimate the manifold of given feature vectors"""

    def __init__(
        self,
        distance_block: DistanceBlock,
        features: torch.Tensor | npt.NDArray[np.floating],
        row_batch_size: int = 2500,
        col_batch_size: int = 5000,
        neighbor_sizes: list[int] = [3],
        clamp_to_percentile: float | None = None,
        eps: float = 1e-5,
    ) -> None:
        """Estimate the manifold of given feature vectors.

        Args:
            distance_block (DistanceBlock): DistanceBlock object that distributes pairwise distance calculation .
            features (np.array | torch.Tensor): Matrix of feature vectors to estimate their manifold.
            row_batch_size (int): Row batch size to compute pairwise distances (parameter to trade-off between memory usage and performance).
            col_batch_size (int): Column batch size to compute pairwise distances.
            nhood_sizes (list): Number of neighbors used to estimate the manifold.
            clamp_to_percentile (float | None): Prune hyperspheres that have radius larger than the given percentile.
            eps (float): Small number for numerical stability.
        """
        self._device: torch.device = distance_block.device
        if not isinstance(features, torch.Tensor):
            features = torch.as_tensor(
                features, dtype=torch.float32, device=self._device
            )
        else:
            features = features.to(self._device)

        num_images = features.shape[0]

        self._neighbor_sizes: list[int] = neighbor_sizes
        self._num_neighbor_sizes: int = len(self._neighbor_sizes)
        self._eps: float = eps
        self._row_batch_size: int = row_batch_size
        self._col_batch_size: int = col_batch_size
        self._ref_features: torch.Tensor = features
        self._distance_block: DistanceBlock = distance_block

        # Estimate manifold of features by calculating distances to k-NN of each sample.
        # Store the distance from each sample to its $k$-th nearest neighbor (manifold radius).
        self._distance: torch.Tensor = torch.zeros(
            (num_images, self._num_neighbor_sizes), device=self._device
        )

        max_k = max(self._neighbor_sizes) + 1

        # Iteratively compute the pairwise distances between the reference features.
        for begin_1 in range(0, num_images, row_batch_size):
            end_1 = min(begin_1 + row_batch_size, num_images)
            row_batch = features[begin_1:end_1]

            # Temporarily store the distances between the current row_batch and all features
            distance_batch = torch.zeros(
                (end_1 - begin_1, num_images), device=self._device
            )

            for begin_2 in range(0, num_images, col_batch_size):
                end_2 = min(begin_2 + col_batch_size, num_images)
                col_batch = features[begin_2:end_2]

                # Compute the distances between batches.
                dist = self._distance_block.pairwise_distances(row_batch, col_batch)
                distance_batch[:, begin_2:end_2] = dist

            # Use topk to find the nearest neighbors. Note: The smallest distance is the sample itself (distance is 0), so we look for the (k+1)-th neighbor.
            # topk returns the largest values, so taking topk of negative distances is equivalent to finding the smallest distances.

            vals, _ = torch.topk(distance_batch, k=max_k, largest=False, dim=1)

            # Extract the distance at a specified $k$ as the hypersphere radius.
            for i, k in enumerate(self._neighbor_sizes):
                self._distance[begin_1:end_1, i] = vals[:, k]

        if clamp_to_percentile is not None:
            for i in range(self._num_neighbor_sizes):
                # torch.quantile corresponds to np.percentile, with the parameter range being 0.0 to 1.0.
                q = clamp_to_percentile / 100.0
                max_dist = torch.quantile(self._distance[:, i], q)
                # Set radii exceeding the threshold to 0
                self._distance[self._distance[:, i] > max_dist, i] = 0.0

    @torch.no_grad()
    def evaluate(
        self,
        eval_features,
        return_realism: bool = False,
        return_neighbors: bool = False,
    ):
        """Evaluate whether the new feature vector lies on the estimated manifold."""
        if not isinstance(eval_features, torch.Tensor):
            eval_features = torch.as_tensor(
                eval_features, dtype=torch.float32, device=self._device
            )
        else:
            eval_features = eval_features.to(self._device)

        num_eval_images = eval_features.shape[0]
        num_ref_images = self._distance.shape[0]

        # Initialize the result tensor on the GPU
        batch_predictions = torch.zeros(
            (num_eval_images, self._num_neighbor_sizes),
            dtype=torch.float32,
            device=self._device,
        )
        max_realism_score = torch.zeros(
            (num_eval_images,), dtype=torch.float32, device=self._device
        )
        nearest_indices = torch.zeros(
            (num_eval_images,), dtype=torch.int64, device=self._device
        )

        for begin_1 in range(0, num_eval_images, self._row_batch_size):
            end_1 = min(begin_1 + self._row_batch_size, num_eval_images)
            feature_batch = eval_features[begin_1:end_1]
            current_batch_size = end_1 - begin_1

            # Temporarily store the distance matrix between the current eval_batch and all ref_features, with a shape of [current_batch_size, num_ref_images].
            distance_batch = torch.zeros(
                (current_batch_size, num_ref_images),
                dtype=torch.float32,
                device=self._device,
            )

            for begin_2 in range(0, num_ref_images, self._col_batch_size):
                end_2 = min(begin_2 + self._col_batch_size, num_ref_images)
                ref_batch = self._ref_features[begin_2:end_2]

                distance_batch[:, begin_2:end_2] = (
                    self._distance_block.pairwise_distances(feature_batch, ref_batch)
                )

            # From the minibatch of new feature vectors, determine if they are in the estimated manifold.
            # If a feature vector is inside a hypersphere of some reference sample, then
            # the new sample lies at the estimated manifold.
            # The radii of the hyperspheres are determined from distances of neighborhood size k.
            # distance_batch: [batch1, num_ref] -> unsqueeze to [batch1, num_ref, 1]
            # self._distance: [num_ref, num_nhoods] -> unsqueeze to [1, num_ref, num_nhoods]
            # Result: [batch1, num_ref, num_nhoods]
            samples_in_manifold = distance_batch.unsqueeze(
                2
            ) <= self._distance.unsqueeze(0)

            # Apply any along the num_ref dimension to determine if it is True as long as it lies within any single sphere.
            batch_predictions[begin_1:end_1] = torch.any(samples_in_manifold, dim=1).to(
                torch.int32
            )

            # Calculate Realism Score
            # Formula: radius / distance. Take the maximum value across all reference samples.
            # self._distance[:, 0] is the radius for the first neighborhood size.
            realism_ratios = self._distance[:, 0].unsqueeze(0) / (
                distance_batch + self._eps
            )
            max_realism_score[begin_1:end_1], _ = torch.max(realism_ratios, dim=1)

            # Calculate the nearest neighbor index
            nearest_indices[begin_1:end_1] = torch.argmin(distance_batch, dim=1)

        results = [batch_predictions]
        if return_realism:
            results.append(max_realism_score)
        if return_neighbors:
            results.append(nearest_indices)

        return tuple(results) if len(results) > 1 else results[0]


def knn_precision_recall_features(
    ref_features,
    eval_features,
    neighbor_sizes: list[int] = [3],
    row_batch_size: int = 10000,
    col_batch_size: int = 50000,
    device: str = "cuda",
):
    """Calculate the k-NN Precision and Recall between two sets of feature vectors

    Args:
        ref_features (np.array | torch.Tensor): Feature vector matrix of reference (real) images.
        eval_features (np.array | torch.Tensor): Feature vector matrix of evaluation (generated) images.
        neighbor_sizes (List[int]): A list of neighborhood sizes (values of k).
        row_batch_size (int): Row batch size for distance computation (balancing memory and speed).
        col_batch_size (int): Column batch size for distance computation.
        device (str): Computation device ('cuda' or 'cpu').
    """
    state = dict()
    num_images = ref_features.shape[0]
    num_features = ref_features.shape[1]

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    distance_block = DistanceBlock(num_features, device=dev)

    print(f"Estimating manifold with {num_images} reference samples...")
    ref_manifold = ManifoldEstimator(
        distance_block, ref_features, row_batch_size, col_batch_size, neighbor_sizes
    )

    print(f"Estimating manifold with {eval_features.shape[0]} evaluation samples...")
    eval_manifold = ManifoldEstimator(
        distance_block, eval_features, row_batch_size, col_batch_size, neighbor_sizes
    )

    print("Evaluating k-NN precision and recall...")
    start_time = time.time()

    # Precision: Evaluates the proportion of generated samples that fall within the real manifold.
    # Returns a shape of [num_eval, num_nhoods].
    precision_batch = ref_manifold.evaluate(eval_features)

    state["precision"] = precision_batch.mean(dim=0).cpu().numpy() # type: ignore

    # Recall: Evaluates the proportion of real samples that fall within the generated manifold.
    # Returns a shape of [num_ref, num_nhoods].

    recall_batch = eval_manifold.evaluate(ref_features)
    state["recall"] = recall_batch.mean(dim=0).cpu().numpy() # type: ignore

    elapsed = time.time() - start_time
    print(f"Evaluated k-NN precision and recall in: {elapsed:.4g}s")

    return state
