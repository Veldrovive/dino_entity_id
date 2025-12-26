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
from typing import List, Union, Tuple
import math

dotenv.load_dotenv()
from pillow_heif import register_heif_opener
register_heif_opener()

class DinoV3FeatureExtractor:
    def __init__(self, checkpoint="facebook/dinov3-vits16-pretrain-lvd1689m", device="cuda", hf_token=None):
        self.device = device
        self.patch_size = 16 
        
        try:
            self.processor = AutoImageProcessor.from_pretrained(checkpoint)
            self.model = AutoModel.from_pretrained(checkpoint, trust_remote_code=True).to(self.device)
        except OSError:
            print("Model might be gated or requires token.")
            if hf_token:
                login(hf_token)
                self.processor = AutoImageProcessor.from_pretrained(checkpoint)
                self.model = AutoModel.from_pretrained(checkpoint, trust_remote_code=True).to(self.device)
            else:
                raise

        if hasattr(self.model.config, "patch_size"):
            self.patch_size = self.model.config.patch_size
        
        self.model.eval()

    def _ensure_list(self, inputs):
        if isinstance(inputs, list):
            return inputs, True
        return [inputs], False

    def smart_resize_and_pad(self, images: Union[Image.Image, List[Image.Image]], desired_side_len=1024):
        """
        1. Resizes image so longest side is desired_side_len.
        2. Pads onto a square black canvas.
        
        Returns:
            padded_images: List[Image.Image] (All square and same size)
            grid_sizes: List[Tuple(h_patches, w_patches)] - The dimensions of the valid content in patches
            original_sizes: List[Tuple(w, h)]
        """
        image_list, is_batch = self._ensure_list(images)
        processed_images = []
        grid_sizes = []
        original_sizes = []
        
        assert (desired_side_len / self.patch_size).is_integer(), "desired_side_len must be multiple of patch_size"

        for img in image_list:
            w, h = img.size
            original_sizes.append((w, h))
            
            # 1. Scale longest side to desired_side_len
            scale = desired_side_len / max(w, h)
            new_w = w * scale
            new_h = h * scale
            
            # 2. Snap dimensions to patch multiples
            resize_w = int(round(new_w / self.patch_size)) * self.patch_size
            resize_h = int(round(new_h / self.patch_size)) * self.patch_size
            
            resize_w = min(resize_w, desired_side_len)
            resize_h = min(resize_h, desired_side_len)
            
            resized_img = img.resize((resize_w, resize_h), resample=Image.BICUBIC)
            
            # 3. Paste onto square canvas (Top-Left alignment)
            padded_img = Image.new("RGB", (desired_side_len, desired_side_len), (0, 0, 0))
            padded_img.paste(resized_img, (0, 0))
            processed_images.append(padded_img)
            
            # 4. Calculate valid grid dimensions
            valid_grid_h = resize_h // self.patch_size
            valid_grid_w = resize_w // self.patch_size
            grid_sizes.append((valid_grid_h, valid_grid_w))

        return processed_images, grid_sizes, original_sizes

    def extract_patch_features(self, images: Union[Image.Image, List[Image.Image]], desired_side_len=1024) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """
        Extracts features and slices off the padding.
        
        Returns:
            features_list: List[torch.Tensor]
                           A list where each element is a tensor of shape (Valid_Grid_H, Valid_Grid_W, Dim).
                           Shapes will vary between images in the batch depending on aspect ratio.
            cls_tokens: Tensor (Batch, Dim)
        """
        # 1. Resize and Pad
        padded_images, grid_sizes, _ = self.smart_resize_and_pad(images, desired_side_len)
        
        # 2. Process Batch
        inputs = self.processor(
            images=padded_images,
            do_resize=False, 
            do_center_crop=False,
            do_pad=False,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            last_hidden_state = outputs.last_hidden_state
            
            # DINOv3: [CLS, REG*4, PATCHES...]
            cls_tokens = last_hidden_state[:, 0, :] 
            patch_tokens = last_hidden_state[:, 5:, :] 
            
            # Reshape patches to full square grid first
            grid_dim = desired_side_len // self.patch_size
            b, n_patches, dim = patch_tokens.shape
            
            # Safety check
            if n_patches != grid_dim * grid_dim:
                grid_dim = int(math.sqrt(n_patches))
            
            # (Batch, Max_H, Max_W, Dim)
            full_grid_embeddings = patch_tokens.reshape(b, grid_dim, grid_dim, dim)

        # 3. Slice off padding based on grid_sizes
        features_list = []
        full_grid_embeddings = full_grid_embeddings.cpu()
        
        for i, (valid_h, valid_w) in enumerate(grid_sizes):
            # Slice top-left valid region
            # Shape: (Valid_H, Valid_W, Dim)
            valid_features = full_grid_embeddings[i, :valid_h, :valid_w, :].clone()
            features_list.append(valid_features)

        return features_list, cls_tokens.cpu()

    def visualize_dim_red(self, images: Union[Image.Image, List[Image.Image]], alpha=0.5, method="pca", desired_side_len=1024):
        """
        Visualizes features by performing PCA/UMAP on the valid patches.
        Reconstructs the image by placing the rectangular PCA result back onto the square canvas.
        """
        image_list, is_batch = self._ensure_list(images)
        
        # 1. Extract List of Features
        features_list, _ = self.extract_patch_features(image_list, desired_side_len)

        output_blended = []
        output_raw = []
        for image, embeddings in zip(image_list, features_list):
            h_grid, w_grid = embeddings.shape[:2]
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
                size=(image.height, image.width), 
                mode='nearest' # Use 'bilinear' if you want it smooth
            ).squeeze(0).permute(1, 2, 0).numpy()
            
            # 6. Overlay
            original_np = np.array(image) / 255.0
            
            # Blend: (1-alpha)*Original + alpha*PCA
            blended = (1 - alpha) * original_np + alpha * upscaled_pca
            blended = np.clip(blended, 0, 1)
            
            # Convert back to PIL for display
            # return Image.fromarray((blended * 255).astype(np.uint8)), Image.fromarray((upscaled_pca * 255).astype(np.uint8))
            output_blended.append(Image.fromarray((blended * 255).astype(np.uint8)))
            output_raw.append(Image.fromarray((upscaled_pca * 255).astype(np.uint8)))
        
        if not is_batch:
            return output_blended[0], output_raw[0]
        return output_blended, output_raw

    def get_pixel_to_embedding_map(self, images: Union[Image.Image, List[Image.Image]], desired_side_len=1024):
        """
        Returns mapping functions.
        Modified to work with the list of variably-sized tensors.
        """
        image_list, is_batch = self._ensure_list(images)
        
        # Get processed data
        # We need original sizes to map clicks on original image -> embedding
        padded_imgs, grid_sizes, original_sizes = self.smart_resize_and_pad(image_list, desired_side_len)
        features_list, _ = self.extract_patch_features(image_list, desired_side_len)
        
        results = []
        
        for i, img in enumerate(image_list):
            orig_w, orig_h = original_sizes[i]
            embeddings = features_list[i] # Shape: (Valid_Grid_H, Valid_Grid_W, Dim)
            valid_grid_h, valid_grid_w, _ = embeddings.shape
            
            # Calculate physical size of the valid area in the padded image
            valid_pixel_w = valid_grid_w * self.patch_size
            valid_pixel_h = valid_grid_h * self.patch_size
            
            # Scale factor: Original Image -> Resized Valid Area
            scale_x = valid_pixel_w / orig_w
            scale_y = valid_pixel_h / orig_h
            
            bbox_to_embedding = {}
            patch_size = self.patch_size
            
            # Build BBox Map (Iterate over the specific valid shape)
            for r in range(valid_grid_h):
                for c in range(valid_grid_w):
                    rx1 = c * patch_size
                    ry1 = r * patch_size
                    rx2 = (c + 1) * patch_size
                    ry2 = (r + 1) * patch_size
                    
                    # Project back to original coordinates
                    ox1 = int(round(rx1 / scale_x))
                    oy1 = int(round(ry1 / scale_y))
                    ox2 = int(round(rx2 / scale_x))
                    oy2 = int(round(ry2 / scale_y))
                    
                    bbox_key = (ox1, oy1, ox2, oy2)
                    bbox_to_embedding[bbox_key] = embeddings[r, c]

            # Query Function closure
            def make_query_pixel(sc_x, sc_y, p_size, w_lim, h_lim, embs):
                def query_pixel(x, y):
                    # 1. Project Original Coords -> Resized Coords
                    x_res = x * sc_x
                    y_res = y * sc_y
                    
                    # 2. Find Grid Cell
                    grid_x = int(x_res // p_size)
                    grid_y = int(y_res // p_size)
                    
                    # 3. Clamp to tensor dimensions
                    grid_x = min(max(grid_x, 0), w_lim - 1)
                    grid_y = min(max(grid_y, 0), h_lim - 1)
                    
                    embed = embs[grid_y, grid_x]
                    
                    # 4. Map back bbox
                    rx1 = grid_x * p_size
                    ry1 = grid_y * p_size
                    rx2 = (grid_x + 1) * p_size
                    ry2 = (grid_y + 1) * p_size
                    
                    orig_bbox = (rx1 / sc_x, ry1 / sc_y, rx2 / sc_x, ry2 / sc_y)
                    return embed, orig_bbox
                return query_pixel

            query_fn = make_query_pixel(scale_x, scale_y, self.patch_size, valid_grid_w, valid_grid_h, embeddings)
            results.append((query_fn, bbox_to_embedding))

        if not is_batch:
            return results[0]
        return results

    def visualize_dim_red_orig_img(self, images: Union[Image.Image, List[Image.Image]], alpha=0.5, method="pca", desired_side_len=1024):
        """
        Visualizes features directly onto original image dimensions using the bbox map.
        """
        image_list, is_batch = self._ensure_list(images)
        
        # 1. Get mappings (runs extraction internally)
        map_results = self.get_pixel_to_embedding_map(image_list, desired_side_len)
        
        all_embeddings = []
        metadata = [] # (image_index, bbox)
        
        for i, (_, bbox_map) in enumerate(map_results):
            for bbox, emb in bbox_map.items():
                all_embeddings.append(emb.numpy())
                metadata.append((i, bbox))
                
        # 2. Global Dim Reduction
        all_embeddings_np = np.array(all_embeddings)
        
        if method == "pca":
            reducer = PCA(n_components=3)
            features = reducer.fit_transform(all_embeddings_np)
        elif method == "umap":
            reducer = UMAP(n_components=3)
            features = reducer.fit_transform(all_embeddings_np)
            
        m_min = features.min(axis=0)
        m_max = features.max(axis=0)
        features = (features - m_min) / (m_max - m_min)
        
        # 3. Paint Features onto Original Size Canvases
        output_blended = []
        output_raw = []
        
        # Create empty canvases at ORIGINAL image sizes
        canvases = [np.zeros((img.height, img.width, 3)) for img in image_list]
        
        for idx, (img_idx, bbox) in enumerate(metadata):
            x1, y1, x2, y2 = bbox
            color = features[idx]
            
            # Safe indexing
            x1, x2 = max(0, x1), min(canvases[img_idx].shape[1], x2)
            y1, y2 = max(0, y1), min(canvases[img_idx].shape[0], y2)
            
            if x2 > x1 and y2 > y1:
                canvases[img_idx][y1:y2, x1:x2] = color
            
        for i, img in enumerate(image_list):
            original_np = np.array(img) / 255.0
            pca_grid = canvases[i]
            
            blended = (1 - alpha) * original_np + alpha * pca_grid
            blended = np.clip(blended, 0, 1)
            
            output_blended.append(Image.fromarray((blended * 255).astype(np.uint8)))
            output_raw.append(Image.fromarray((pca_grid * 255).astype(np.uint8)))
            
        if not is_batch:
            return output_blended[0], output_raw[0]
        return output_blended, output_raw

# --- Usage Example ---
if __name__ == "__main__":
    checkpoint = "facebook/dinov3-vits16-pretrain-lvd1689m"
    extractor = DinoV3FeatureExtractor(checkpoint=checkpoint, device="cuda" if torch.cuda.is_available() else "cpu")
    
    # Setup
    import requests
    from io import BytesIO
    from pathlib import Path
    test_dir = Path(__file__).parent / "test"
    dino_dim_red_dir = test_dir / "dino_dim_red"
    dino_dim_red_dir.mkdir(parents=True, exist_ok=True)
    
    # Load Images
    img_url = "https://dl.fbaipublicfiles.com/dinov3/notebooks/pca/test_image.jpg"
    response = requests.get(img_url)
    main_img = Image.open(BytesIO(response.content)).convert("RGB")

    batch_images = [main_img]
    imgs_dir = test_dir / "imgs"
    if imgs_dir.exists():
        for img_file in imgs_dir.iterdir():
            if img_file.is_file() and img_file.suffix.lower() in ['.jpg', '.png', '.jpeg', '.heic']:
                batch_images.append(Image.open(img_file).convert("RGB"))
    
    print(f"Batch size: {len(batch_images)}")

    # 1. Extract Features (New List Format)
    features, cls_tok = extractor.extract_patch_features(batch_images)
    print(f"Feature list length: {len(features)}")
    print(f"Image 0 features shape: {features[0].shape}") # Should be (H, W, Dim)

    # 2. Visualize
    blended_list, raw_list = extractor.visualize_dim_red(batch_images, method="pca", alpha=0.7)
    
    # Handle single image return for loop
    if not isinstance(blended_list, list):
        blended_list = [blended_list]
        raw_list = [raw_list]

    for i, (blended, raw) in enumerate(zip(blended_list, raw_list)):
        plt.figure(figsize=(12, 6))
        plt.subplot(1, 3, 1)
        plt.title(f"Original {i}")
        # Resize original merely for display in plot alongside padded result
        plt.imshow(batch_images[i].resize(blended.size)) 
        plt.axis('off')
    
        plt.subplot(1, 3, 2)
        plt.title("PCA Features (Raw)")
        plt.imshow(raw)
        plt.axis('off')
    
        plt.subplot(1, 3, 3)
        plt.title("Overlay")
        plt.imshow(blended)
        plt.axis('off')

        plt.savefig(dino_dim_red_dir / f"batch_sliced_{i}.png")
        plt.close()
        print(f"Saved result {i}")