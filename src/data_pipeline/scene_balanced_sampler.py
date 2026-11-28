import random
from collections import defaultdict

from torch.utils.data import Sampler


class SceneBalancedSampler(Sampler):

    GROUP_PROPORTIONS = {
        "positive_oil": 0.45,
        "oil_empty": 0.10,
        "no_oil": 0.225,
        "lookalike": 0.225,
    }

    COVERAGE_PROPORTIONS = {
        "trace": 0.10,
        "very_low": 0.15,
        "low": 0.15,
        "moderate": 0.25,
        "high": 0.25,
        "very_high": 0.10,
    }

    def __init__(
        self,
        dataset,
        epoch_size=44005,
        seed=42,
    ):

        self.dataset = dataset
        self.epoch_size = epoch_size
        self.seed = seed
        self.epoch = 0

        if dataset.split != "train":
            raise ValueError(
                "SceneBalancedSampler is only for training datasets."
            )

        if epoch_size <= 0:
            raise ValueError("epoch_size must be positive.")

        self.pools = {
            "positive_oil": defaultdict(lambda: defaultdict(list)),
            "oil_empty": defaultdict(list),
            "no_oil": defaultdict(list),
            "lookalike": defaultdict(list),
        }

        self._build_pools()

        self.group_quotas = self._allocate(
            epoch_size,
            self.GROUP_PROPORTIONS,
        )

        positive_quota = self.group_quotas["positive_oil"]

        self.coverage_quotas = self._allocate(
            positive_quota,
            self.COVERAGE_PROPORTIONS,
        )

        self._validate_pools()

    @staticmethod
    def _allocate(total, proportions):

        """
        Largest-remainder allocation.

        Guarantees that integer quotas sum exactly to total.
        """

        raw = {
            key: total * proportion
            for key, proportion in proportions.items()
        }

        quotas = {
            key: int(value)
            for key, value in raw.items()
        }

        remaining = total - sum(quotas.values())

        order = sorted(
            proportions.keys(),
            key=lambda key: raw[key] - quotas[key],
            reverse=True,
        )

        for key in order[:remaining]:
            quotas[key] += 1

        return quotas

    def _build_pools(self):

        for index, record in enumerate(self.dataset.records):

            category = record["category"]
            coverage = record["coverage_bin"]
            scene_id = record["scene_id"]
            oil_pixels = int(record["oil_pixels"])

            if category == "oil":

                if oil_pixels > 0:

                    self.pools["positive_oil"][
                        coverage
                    ][scene_id].append(index)

                else:

                    self.pools["oil_empty"][
                        scene_id
                    ].append(index)

            elif category == "no_oil":

                self.pools["no_oil"][
                    scene_id
                ].append(index)

            elif category == "lookalike":

                self.pools["lookalike"][
                    scene_id
                ].append(index)

            else:

                raise ValueError(
                    f"Unknown category: {category}"
                )

    def _validate_pools(self):

        expected = {
            "positive_oil": 16792,
            "oil_empty": 24270,
            "no_oil": 23471,
            "lookalike": 23478,
        }

        for group, expected_count in expected.items():

            if group == "positive_oil":

                actual = sum(
                    len(patches)
                    for scenes in self.pools[group].values()
                    for patches in scenes.values()
                )

            else:

                actual = sum(
                    len(patches)
                    for patches in self.pools[group].values()
                )

            if actual != expected_count:

                raise ValueError(
                    f"{group}: expected {expected_count}, "
                    f"found {actual}"
                )

        for coverage in self.COVERAGE_PROPORTIONS:

            if coverage not in self.pools["positive_oil"]:
                raise ValueError(
                    f"Missing positive coverage group: {coverage}"
                )

    @staticmethod
    def _scene_balanced_cycle(scene_pools, rng):

        """
        Create a shuffled cycle.

        Visits scenes in randomized round-robin order,
        selecting one patch per scene in each round.
        """

        scene_items = []

        for scene_id, indices in scene_pools.items():

            shuffled_indices = list(indices)
            rng.shuffle(shuffled_indices)

            scene_items.append(
                [scene_id, shuffled_indices]
            )

        rng.shuffle(scene_items)

        cycle = []

        while True:

            added = False

            for scene_id, indices in scene_items:

                if indices:

                    cycle.append(indices.pop())

                    added = True

            if not added:
                break

        return cycle

    def _sample_stratum(
        self,
        scene_pools,
        quota,
        rng,
    ):

        """
        Sample without replacement first.

        If quota exceeds the pool, start additional
        shuffled cycles only after all unique patches
        have been selected.
        """

        cycle = self._scene_balanced_cycle(
            scene_pools,
            rng,
        )

        if not cycle:
            raise ValueError("Cannot sample from an empty pool.")

        result = []

        while len(result) < quota:

            remaining = quota - len(result)

            if remaining >= len(cycle):

                result.extend(cycle)

            else:

                result.extend(cycle[:remaining])

            if len(result) < quota:

                cycle = self._scene_balanced_cycle(
                    scene_pools,
                    rng,
                )

        return result

    def __iter__(self):

        rng = random.Random(
            self.seed + self.epoch
        )

        selected = []

        # --------------------------------------------------
        # 1. Positive oil coverage groups
        # --------------------------------------------------

        for coverage, quota in self.coverage_quotas.items():

            scene_pools = self.pools["positive_oil"][coverage]

            indices = self._sample_stratum(
                scene_pools,
                quota,
                rng,
            )

            selected.extend(indices)

        # --------------------------------------------------
        # 2. Empty oil-scene patches
        # --------------------------------------------------

        indices = self._sample_stratum(
            self.pools["oil_empty"],
            self.group_quotas["oil_empty"],
            rng,
        )

        selected.extend(indices)

        # --------------------------------------------------
        # 3. No-oil patches
        # --------------------------------------------------

        indices = self._sample_stratum(
            self.pools["no_oil"],
            self.group_quotas["no_oil"],
            rng,
        )

        selected.extend(indices)

        # --------------------------------------------------
        # 4. Lookalike patches
        # --------------------------------------------------

        indices = self._sample_stratum(
            self.pools["lookalike"],
            self.group_quotas["lookalike"],
            rng,
        )

        selected.extend(indices)

        # Shuffle final epoch order.
        rng.shuffle(selected)

        if len(selected) != self.epoch_size:

            raise RuntimeError(
                f"Expected {self.epoch_size} samples, "
                f"generated {len(selected)}"
            )

        self.epoch += 1

        return iter(selected)

    def __len__(self):

        return self.epoch_size

    def set_epoch(self, epoch):

        """
        Explicitly set epoch number.

        Useful when resuming training.
        """

        self.epoch = epoch