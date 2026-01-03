import torch
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModel
from PIL import Image
import numpy as np
from sklearn.decomposition import PCA
from umap import UMAP
import matplotlib.pyplot as plt
from huggingface_hub import login
import dotenv
dotenv.load_dotenv()
from pillow_heif import register_heif_opener
register_heif_opener()

class DinoV3FeatureExtractor:
    def __init__(self, checkpoint="facebook/dinov3-vits16-pretrain-lvd1689m", device="cuda", hf_token=None):
        self.device = device
        self.patch_size = 16 # Default for DINOv3 is usually 16, DINOv2 often 14. check config.
        
        # Load Processor and Model
        try:
            self.processor = AutoImageProcessor.from_pretrained(checkpoint)
            # DINOv3 might rely on specific implementations, ensuring trust_remote_code=True if needed
            self.model = AutoModel.from_pretrained(checkpoint, trust_remote_code=True).to(self.device)
        except OSError:
            print("Model might be gated or requires token.")
            if hf_token:
                login(hf_token)
                self.processor = AutoImageProcessor.from_pretrained(checkpoint)
                self.model = AutoModel.from_pretrained(checkpoint, trust_remote_code=True).to(self.device)
            else:
                raise

        # Check patch size from config if available, otherwise default to 16
        if hasattr(self.model.config, "patch_size"):
            self.patch_size = self.model.config.patch_size
        else:
            print(f"Patch size not detected from config. Defaulting to {self.patch_size}")
        
        self.model.eval()

    def smart_resize(self, image, desired_side_len=1024):
        """
        Resizes the image so that the max side length is desired_side_len. Scales x and y such that we are as close to the
        same aspect ratio as possible while having sides exactly a multiple of patch_size.
        """
        assert (desired_side_len / self.patch_size).is_integer(), "desired_side_len must be a multiple of patch_size"
        w, h = image.size
        perfect_scale = desired_side_len / max(w, h)
        perfect_w = w * perfect_scale
        perfect_h = h * perfect_scale

        best_w = int(round(perfect_w / self.patch_size)) * self.patch_size
        best_h = int(round(perfect_h / self.patch_size)) * self.patch_size

        return image.resize((best_w, best_h), resample=Image.BICUBIC)
        

    def extract_patch_features(self, image):
        """
        Extracts features for all patches.
        Returns:
            grid_embeddings: tensor of shape (H_grid, W_grid, Embedding_Dim)
            cls_token: tensor of shape (Embedding_Dim)
            spatial_shape: tuple (H_grid, W_grid)
        """
        # 1. Manual Preprocessing (Normalization only, no resizing/cropping)
        # We handle resizing externally to control dimensions precisely
        inputs = self.processor(
            images=image,
            do_resize=False, 
            do_center_crop=False,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            # forward pass
            outputs = self.model(**inputs)
            
            # shape: (Batch, Sequence_Length, Dim)
            last_hidden_state = outputs.last_hidden_state
            
            # Separate CLS token and Patches
            # Usually index 0 is CLS, 1: end are patches
            # But for dinov3 we also have 4 register patches
            cls_token = last_hidden_state[0, 0, :]
            register_patches = last_hidden_state[0, 1:5, :]
            patch_tokens = last_hidden_state[0, 5:, :]

            # Reshape patches to 2D Grid
            # The model input was (H, W). Number of patches along height = H // patch_size
            h_img, w_img = inputs['pixel_values'].shape[-2:]
            h_grid = h_img // self.patch_size
            w_grid = w_img // self.patch_size
            
            # Validate shapes
            if patch_tokens.shape[0] != h_grid * w_grid:
                # Fallback for models with registers or unusual outputs
                print(f"Warning: Expected {h_grid*w_grid} patches, got {patch_tokens.shape[0]}. Returning flat.")
                return patch_tokens, cls_token, (h_grid, w_grid)

            grid_embeddings = patch_tokens.reshape(h_grid, w_grid, -1)

        return grid_embeddings.cpu(), cls_token.cpu(), (h_grid, w_grid)

    def visualize_dim_red(self, image, alpha=0.5, method="pca"):
        """
        Performs PCA on patches and overlays the result on the original image.
        """
        # 1. Resize and Extract
        resized_img = self.smart_resize(image)
        embeddings, _, (h_grid, w_grid) = self.extract_patch_features(resized_img)
        
        # Flatten for PCA: (N_patches, Dim)
        flat_embeddings = embeddings.reshape(-1, embeddings.shape[-1]).numpy()
        
        # 2. Compute PCA
        # We use 3 components to map to RGB
        if method == "pca":
            pca = PCA(n_components=3)
            features = pca.fit_transform(flat_embeddings)
        elif method == "umap":
            umap = UMAP(n_components=3)
            features = umap.fit_transform(flat_embeddings)
        
        # 3. Normalize to [0, 1] for visualization
        # Min-Max normalization is standard for PCA viz
        m_min = features.min(axis=0)
        m_max = features.max(axis=0)
        features = (features - m_min) / (m_max - m_min)
        
        # 4. Reshape back to grid (H_grid, W_grid, 3)
        pca_img_grid = features.reshape(h_grid, w_grid, 3)
        
        # 5. Upscale grid to image size (Nearest Neighbor to see blocks)
        # Using pure numpy/cv2 for this or torch interpolation
        pca_tensor = torch.tensor(pca_img_grid).permute(2, 0, 1).unsqueeze(0) # (1, 3, H_grid, W_grid)
        
        upscaled_pca = F.interpolate(
            pca_tensor, 
            size=(resized_img.height, resized_img.width), 
            mode='nearest' # Use 'bilinear' if you want it smooth
        ).squeeze(0).permute(1, 2, 0).numpy()
        
        # 6. Overlay
        original_np = np.array(resized_img) / 255.0
        
        # Blend: (1-alpha)*Original + alpha*PCA
        blended = (1 - alpha) * original_np + alpha * upscaled_pca
        blended = np.clip(blended, 0, 1)
        
        # Convert back to PIL for display
        return Image.fromarray((blended * 255).astype(np.uint8)), Image.fromarray((upscaled_pca * 255).astype(np.uint8))

    def visualize_dim_red_orig_img(self, image, alpha=0.5, method="pca"):
        """
        Uses get_pixel_to_embedding_map to visualize PCA over the original image
        """
        _, bbox_to_embedding = self.get_pixel_to_embedding_map(image)
        pixel_embedding_grid = np.zeros((image.height, image.width, 3))
        
        all_embeddings = np.array(list(bbox_to_embedding.values()))
        if method == "pca":
            pca = PCA(n_components=3)
            features = pca.fit_transform(all_embeddings)
        elif method == "umap":
            umap = UMAP(n_components=3)
            features = umap.fit_transform(all_embeddings)
        
        m_min = features.min(axis=0)
        m_max = features.max(axis=0)
        features = (features - m_min) / (m_max - m_min)
        for bbox, red_embedding in zip(bbox_to_embedding.keys(), features):
            x1, y1, x2, y2 = bbox
            pixel_embedding_grid[y1:y2, x1:x2] = red_embedding
        
        original_np = np.array(image) / 255.0
        
        blended = (1 - alpha) * original_np + alpha * pixel_embedding_grid
        blended = np.clip(blended, 0, 1)
        
        return Image.fromarray((blended * 255).astype(np.uint8)), Image.fromarray((pixel_embedding_grid * 255).astype(np.uint8))
        

    def get_pixel_to_embedding_map(self, image):
        """
        Returns:
            query_pixel: function(x, y) -> (embedding, bbox)
            bbox_to_embedding: dict {(x1, y1, x2, y2): embedding_tensor}
        """
        # Store original dimensions
        orig_w, orig_h = image.size
        
        # Resize for model processing
        resized_img = self.smart_resize(image)
        resize_w, resize_h = resized_img.size
        
        # Extract features: (H_grid, W_grid, Dim)
        embeddings, _, (h_grid, w_grid) = self.extract_patch_features(resized_img)
        
        # Calculate Scale Factors (Resize / Original)
        scale_x = resize_w / orig_w
        scale_y = resize_h / orig_h
        patch_size = self.patch_size
        
        # Pre-calculate dictionary mapping
        bbox_to_embedding = {}
        
        for r in range(h_grid):
            for c in range(w_grid):
                # Calculate patch coordinates in Resized Image
                rx1 = c * patch_size
                ry1 = r * patch_size
                rx2 = (c + 1) * patch_size
                ry2 = (r + 1) * patch_size
                
                # Project coordinates back to Original Image
                ox1 = int(round(rx1 / scale_x))
                oy1 = int(round(ry1 / scale_y))
                ox2 = int(round(rx2 / scale_x))
                oy2 = int(round(ry2 / scale_y))
                
                bbox_key = (ox1, oy1, ox2, oy2)
                bbox_to_embedding[bbox_key] = embeddings[r, c]

        def query_pixel(x, y):
            """
            x, y: coordinates in the ORIGINAL image.
            Returns: 
                embedding: Tensor
                bbox: tuple (x1, y1, x2, y2) in ORIGINAL image coordinates
            """
            # Project original pixel to resized image pixel
            x_res = x * scale_x
            y_res = y * scale_y
            
            # Find grid coordinates
            grid_x = int(x_res // patch_size)
            grid_y = int(y_res // patch_size)
            
            # Clamp to boundaries
            grid_x = min(max(grid_x, 0), w_grid - 1)
            grid_y = min(max(grid_y, 0), h_grid - 1)
            
            # Retrieve Embedding
            embed = embeddings[grid_y, grid_x]
            
            # Re-calculate bbox for this specific grid cell
            # (Duplicate logic of loop above, ensures consistency)
            rx1 = grid_x * patch_size
            ry1 = grid_y * patch_size
            rx2 = (grid_x + 1) * patch_size
            ry2 = (grid_y + 1) * patch_size
            
            orig_bbox = (rx1 / scale_x, ry1 / scale_y, rx2 / scale_x, ry2 / scale_y)
            
            return embed, orig_bbox

        return query_pixel, bbox_to_embedding

# --- Usage Example ---
if __name__ == "__main__":
    checkpoint = "facebook/dinov3-vits16-pretrain-lvd1689m"
    # checkpoint = "facebook/dinov3-vit7b16-pretrain-lvd1689m"
    extractor = DinoV3FeatureExtractor(checkpoint=checkpoint, device="cuda" if torch.cuda.is_available() else "cpu")
    
    img_url = "https://dl.fbaipublicfiles.com/dinov3/notebooks/pca/test_image.jpg"
    import requests
    from io import BytesIO
    from pathlib import Path

    test_dir = Path(__file__).parent / "test"
    test_dir.mkdir(exist_ok=True)
    dino_dim_red_dir = test_dir / "dino_dim_red"
    dino_dim_red_dir.mkdir(exist_ok=True)
    
    response = requests.get(img_url)
    img = Image.open(BytesIO(response.content)).convert("RGB")

    method = "pca"
    alpha = 0.7

    def save_pca_viz(img: Image.Image, out_file: Path):
        blended_viz, raw_pca = extractor.visualize_dim_red_orig_img(img, method=method, alpha=alpha)
        plt.figure(figsize=(12, 6))
        plt.subplot(1, 3, 1)
        plt.title("Original")
        plt.imshow(img)
        plt.axis('off')
    
        plt.subplot(1, 3, 2)
        plt.title(f"{method.upper()} Features (Raw)")
        plt.imshow(raw_pca)
        plt.axis('off')
    
        plt.subplot(1, 3, 3)
        plt.title(f"{method.upper()} Overlay")
        plt.imshow(blended_viz)
        plt.axis('off')

        plt.savefig(out_file)
        plt.close()
    
    save_pca_viz(img, dino_dim_red_dir / "reduced.png")

    for img_file in (test_dir / "imgs").iterdir():
        if img_file.is_file():
            print(f"Processing {img_file}")
            img = Image.open(img_file).convert("RGB")
            save_pca_viz(img, dino_dim_red_dir / f"{img_file.stem}.png")

    # 2. Pixel Query Example
    pixel_query_fn = extractor.get_pixel_to_embedding_map(img)
    
    # Query pixel at 100, 100
    emb, rect = pixel_query_fn(100, 100)
    print(f"Pixel (100,100) belongs to patch rect: {rect} (x, y, w, h)")
    print(f"Embedding vector shape: {emb.shape}")