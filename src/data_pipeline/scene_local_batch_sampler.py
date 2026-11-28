from collections import Counter, defaultdict
import random

from torch.utils.data import Sampler


class SceneLocalBatchSampler(Sampler):

    def __init__(
        self,
        dataset,
        sampler,
        batch_size=8,
        seed=None,
    ):
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")

        if not hasattr(dataset, "records"):
            raise AttributeError(
                "Dataset must expose records."
            )

        self.dataset = dataset
        self.sampler = sampler
        self.batch_size = batch_size

        self.seed = (
            seed if seed is not None
            else getattr(sampler, "seed", 42)
        )

        self.epoch = 0
        self._cached_batches = None

        print(
            "SceneLocalBatchSampler initialized | "
            f"Batch size={batch_size} | "
            f"Seed={self.seed}"
        )

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

        if hasattr(self.sampler, "set_epoch"):
            self.sampler.set_epoch(self.epoch)

        self._cached_batches = None

    def _prepare_batches(self):

        if self._cached_batches is not None:
            return self._cached_batches

        selected_indices = list(iter(self.sampler))

        if not selected_indices:
            raise RuntimeError(
                "Underlying sampler returned no patches."
            )

        scene_groups = defaultdict(list)

        for index in selected_indices:

            if not 0 <= index < len(self.dataset.records):
                raise IndexError(
                    f"Invalid dataset index: {index}"
                )

            scene_id = self.dataset.records[index]["scene_id"]

            scene_groups[scene_id].append(index)

        rng = random.Random(
            self.seed + self.epoch + 1_000_003
        )

        batches = []

        for scene_id, indices in scene_groups.items():

            local_indices = indices.copy()
            rng.shuffle(local_indices)

            for start in range(
                0,
                len(local_indices),
                self.batch_size,
            ):

                batch = local_indices[
                    start:start + self.batch_size
                ]

                batches.append(batch)

        rng.shuffle(batches)

        # Verify selected patch frequencies.
        flattened = [
            index
            for batch in batches
            for index in batch
        ]

        if Counter(flattened) != Counter(selected_indices):
            raise RuntimeError(
                "Patch selection frequencies changed."
            )

        # Verify scene locality.
        for batch in batches:

            scenes = {
                self.dataset.records[index]["scene_id"]
                for index in batch
            }

            if len(scenes) != 1:
                raise RuntimeError(
                    "Batch contains multiple scenes."
                )

            if len(batch) > self.batch_size:
                raise RuntimeError(
                    "Batch exceeds configured batch size."
                )

        self._cached_batches = batches

        return self._cached_batches

    def __iter__(self):

        batches = self._prepare_batches()

        try:
            yield from batches

        finally:
            # Clear only after iteration finishes.
            self._cached_batches = None
            self.epoch += 1

    def __len__(self):

        # Reuse the same batch plan if it was already prepared.
        return len(self._prepare_batches())