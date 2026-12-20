import numpy as np
import torch
from torchreid.reid.utils import FeatureExtractor


class ReIDExtractor:
    """
    Wrapper around OSNet for extracting L2-normalized 512D appearance embeddings.
    """
    def __init__(
        self,
        model_name: str = "osnet_x1_0",
        model_path: str = "",
        device: str | None = None,
    ):
        # Auto-select GPU if available, otherwise CPU
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = device
        self.extractor = FeatureExtractor(
            model_name = model_name,
            model_path = model_path,
            device = self.device,
        )


    def extract(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        """
        Extract L2-normalized 512D embeddings from a list of BGR OpenCV crops.
        """
        if not crops_bgr:
            return np.empty((0, 512), dtype=np.float32)

        # Convert OpenCV BGR images to RGB, expected by torchreid
        crops_rgb = [crop[:, :, ::-1].copy() for crop in crops_bgr]

        with torch.no_grad():
            features = self.extractor(crops_rgb) # tensor of shape (N, 512)

        embeddings = features.cpu().numpy().astype(np.float32)

        # L2-normalize vectors so cosine similarity equals dot product
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.clip(norms, a_min=1e-12, a_max=None)

        return embeddings / norms


if __name__ == "__main__":
    # Quick check on a random 256x128 crop
    ext = ReIDExtractor()
    dummy_crop = np.random.randint(0, 255, (256,128,3), dtype=np.uint8)
    vec = ext.extract([dummy_crop])
    print(f"Device: {ext.device}")
    print(f"Output shape: {vec.shape}, L2 norm: {np.linalg.norm(vec[0]):.4f}")