"""Rust-backed continuous and discrete search, vision and recall kernels."""

def pack(weights: list[int]) -> bytes: ...
def unpack(data: bytes, length: int) -> list[int]: ...

class Search:
    """Synchronous (1+2) ternary search minimizing three finite losses."""
    def __init__(self, weights: list[int], seed: int = 0) -> None: ...
    @property
    def weights(self) -> list[int]: ...
    def ask(self, edits: int = 1) -> list[list[int]]: ...
    def tell(self, losses: list[float]) -> int: ...
    def cancel(self) -> None: ...

class Images:
    """Raw 28x28 grayscale or 32x32 planar RGB data and one class byte per image."""
    def __init__(self, pixels: bytes, labels: bytes, channels: int = 1) -> None: ...
    def __len__(self) -> int: ...

class Cnn:
    def __init__(self, seed: int, depth: int = 1, channels: int = 1) -> None: ...
    @property
    def n_weights(self) -> int: ...
    def epoch(
        self, data: Images, arm: str = "refit", batch: int = 1000
    ) -> list[int]: ...
    def evaluate(self, data: Images) -> tuple[int, int, bytes]: ...
    def ridge(
        self, train: Images, test: Images, penalty: float = 100.0
    ) -> tuple[int, bytes]: ...
    def polish(self, train: Images, sweeps: int = 16) -> int: ...
    def checkpoint(self) -> bytes: ...
    def restore(self, weights: bytes) -> None: ...

class Mqar:
    def __init__(self, model: str, seed: int) -> None: ...
    @property
    def n_weights(self) -> int: ...
    def train_phase(self, arm: str = "refit", steps: int = 256) -> list[int]: ...
    def evaluate(
        self,
        seed: int,
        n: int = 512,
        length: int = 32,
        pairs: int = 4,
        rotate: bool = False,
    ) -> tuple[int, int, bytes, bytes]: ...
    def checkpoint(self) -> bytes: ...
    def restore(self, weights: bytes) -> None: ...

class RealSearch:
    """Paired continuous mutations. Score the parent and both proposals on the same batch."""
    def __init__(self, weights: list[float], seed: int = 0) -> None: ...
    @property
    def weights(self) -> list[float]: ...
    def ask(self, radius: float, edits: int = 1) -> list[list[float]]: ...
    def tell(self, losses: list[float]) -> int: ...
    def cancel(self) -> None: ...

class GrayImages:
    """28x28 images with 2x2 average pooling and optional binarization."""
    def __init__(self, pixels: bytes, labels: bytes, binary: bool = False) -> None: ...
    def __len__(self) -> int: ...

class NumericCnn:
    """Choose independent 'real' or 'ternary' filter and head domains."""
    def __init__(
        self, seed: int, filters: str = "real", head: str = "real"
    ) -> None: ...
    def epoch(
        self,
        data: GrayImages,
        arm: str = "refit",
        batch: int = 1000,
        penalty: float = 0.0,
    ) -> list[int]: ...
    def evaluate(self, data: GrayImages) -> tuple[int, float, bytes]: ...
    def ridge(
        self, train: GrayImages, test: GrayImages, penalty: float = 100.0
    ) -> tuple[int, bytes]: ...
    def checkpoint(self) -> list[float]: ...
    def restore(self, weights: list[float]) -> None: ...

def nn_run(
    op: str, dims: list[int], buffers: list[bytes], options: list[float]
) -> list[bytes]: ...
def backprop_forward(
    arch: str, marked: bool, weights: bytes, x: bytes
) -> bytes: ...
def backprop_grad(
    arch: str, marked: bool, weights: bytes, x: bytes, labels: list[int]
) -> tuple[float, bytes]: ...
def backprop_adamw(
    arch: str,
    marked: bool,
    weights: bytes,
    x: bytes,
    labels: list[int],
    batch_size: int,
    passes: int,
    lr: float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.01,
) -> tuple[bytes, float, int]: ...
def es_push_train(
    arch: str,
    marked: bool,
    mode: str,
    weights: bytes,
    x: bytes,
    labels: list[int],
    batch_size: int,
    budget_fwds: int,
    head_lr: float,
    trunk_radius: float,
    seed: int,
) -> tuple[bytes, int, int]: ...
def scaling_forward(
    in_dim: int,
    d: int,
    depth: int,
    classes: int,
    weights: bytes,
    x: bytes,
) -> bytes: ...
def scaling_train(
    in_dim: int,
    d: int,
    depth: int,
    classes: int,
    mode: str,
    weights: bytes,
    x: bytes,
    labels: list[int],
    batch_size: int,
    budget_fwds: int,
    lr: float,
    rho: float = 0.08,
    seed: int = 0,
) -> tuple[bytes, float, int]: ...
def behavior_grid(
    weights: bytes, sizes: list[int], levels: int
) -> tuple[bytes, bytes]: ...
def behavior_best(losses: list[float]) -> int: ...

class MutationBatch:
    def __init__(
        self,
        parent: bytes,
        scales: bytes,
        levels: int,
        blocks: int,
        edits: int,
        radius: float,
        seed: int,
    ) -> None: ...
    @staticmethod
    def rays(
        parent: bytes,
        scales: bytes,
        levels: int,
        blocks: int,
        edits: int,
        radius: float,
        seed: int,
    ) -> MutationBatch: ...
    def probes(self) -> list[bytes]: ...
    def merge(self, code: int) -> bytes: ...
    def select(
        self,
        losses: list[float],
        outputs: list[bytes],
        traces: list[bytes],
        rule: str,
        classes: int,
    ) -> list[tuple[bytes, int, float, float, int]]: ...

class MetalTransformerES:
    """Native Rust + Apple Metal 4 / MPSGraph bfloat16 forward-only Transformer ES engine."""
    @staticmethod
    def is_available() -> bool: ...
    def __init__(
        self,
        is_lang: bool,
        b: int,
        t: int,
        d: int,
        l: int,
        nh: int,
        c: int,
        patch_dim: int = 48,
    ) -> None: ...
    def set_global_weights(
        self,
        in_proj: bytes,
        pos: bytes,
        ln_f_w: bytes,
        ln_f_b: bytes,
        head_w: bytes,
        head_b: bytes,
    ) -> None: ...
    def get_global_weights(
        self,
    ) -> tuple[bytes, bytes, bytes, bytes, bytes, bytes]: ...
    def set_block_weights(
        self,
        s: int,
        ln1_w: bytes,
        ln1_b: bytes,
        wq: bytes,
        wk: bytes,
        wv: bytes,
        wo: bytes,
        ln2_w: bytes,
        ln2_b: bytes,
        wfc1: bytes,
        wfc2: bytes,
    ) -> None: ...
    def get_block_weights(
        self, s: int
    ) -> tuple[bytes, bytes, bytes, bytes, bytes, bytes]: ...
    def forward_eval(self, x_bytes: bytes) -> list[float]: ...
    def train_epoch(
        self,
        x_batches: list[bytes],
        y_batches: list[bytes],
        lr_trunk: float,
        lr_head: float,
        wd: float = 0.01,
        tr_every: int = 4,
        tr_tol: float = 0.02,
        decay_cosine: bool = True,
        step_offset: int = 0,
    ) -> dict[str, float | int]: ...
    def memory_stats(self) -> dict[str, int]: ...
    def forward_features(self, x_bytes: bytes, save_cache: bool = True) -> bytes: ...
    def local_update_with_dh(
        self, dh_bytes: bytes, lr_trunk: float, wd: float = 0.01
    ) -> None: ...
    def enable_spatial_local(
        self, boost_mode: bool = False, seed: int = 9001
    ) -> None: ...
    def forward_eval_ds(self, x_bytes: bytes) -> list[float]: ...
    def train_epoch_spatial(
        self,
        x_batches: list[bytes],
        y_batches: list[bytes],
        lr_trunk: float,
        lr_head: float,
        wd: float = 0.05,
        step_offset: int = 0,
    ) -> dict[str, float | int]: ...
    def train_epoch_spatial_soft(
        self,
        x_batches: list[bytes],
        y_soft_batches: list[bytes],
        lr_trunk: float,
        lr_head: float,
        wd: float = 0.05,
        step_offset: int = 0,
    ) -> dict[str, float | int]: ...
