import torch
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from PIL import Image, ImageDraw, ImageFont
from pillow_heif import register_heif_opener
register_heif_opener()
import cv2
import io
import pathlib
import numpy as np
import random

from dino_reid.data import SAM3Segmentation, SAM3SegmentationInstance

class SAM3Harness:
    def __init__(
        self,
        device: str = "cuda:0",
        confidence_threshold: float = 0.5,
    ):
        self.device = device
        if self.device.startswith("cuda"):
            assert torch.cuda.is_available(), "CUDA is not available"
        elif self.device.startswith("mps"):
            assert torch.backends.mps.is_built(), "MPS is not built"
        elif self.device.startswith("cpu"):
            print(f"WARNING: SAM3 on CPU is not recommended")
        else:
            raise ValueError(f"Unknown device: {device}")
        torch.autocast(device, dtype=torch.bfloat16).__enter__()

        self.model = build_sam3_image_model()
        self.model.to(device)
        self.processor = Sam3Processor(self.model, confidence_threshold=confidence_threshold)

    def segment_image(self, img: Image.Image | bytes, prompts: list[str]) -> SAM3Segmentation:
        if isinstance(img, bytes):
            img = Image.open(io.BytesIO(img))
        img = img.convert("RGB")
        inference_state = self.processor.set_image(img)
        instances = []
        for prompt in prompts:
            self.processor.reset_all_prompts(inference_state)
            out = self.processor.set_text_prompt(state=inference_state, prompt=prompt)
            num_instances = out["masks"].shape[0]
            for i in range(num_instances):
                instances.append(SAM3SegmentationInstance(
                    prompt=prompt,
                    mask=out["masks"][i][0].cpu().numpy(),  # (H, W) of bools
                    box=out["boxes"][i].cpu().float().numpy(),  # (4,) of float
                    score=out["scores"][i].cpu().float().numpy().item(),  # float
                ))
        
        return SAM3Segmentation(
            original_height=img.height,
            original_width=img.width,
            instances=instances,
        )

def visualize_segmentation(
    segmentation: SAM3Segmentation,
    image: Image.Image | bytes,
    output_path: pathlib.Path | str | None = None,
    alpha: float = 0.5,
    indices: list[int] | None = None,
    prompt_filter: list[str] | str | None = None,
    max_dimension: int = 1080,
    outline_width: int = 2,
    show_labels: bool = True,
    font_size: int | None = None,
) -> Image.Image:
    """
    Saves a visualization of segmentation masks with standardized sizing and clean overlaps.
    
    Args:
        segmentation: The segmentation result object.
        image: Source image (PIL or bytes).
        output_path: Destination path.
        alpha: Opacity of the mask fill (0.0 to 1.0).
        indices: Specific indices of instances to visualize.
        prompt_filter: Filter instances by specific prompt text.
        max_dimension: Resize image so longest side is this many pixels. 
                    Helps standardizing line thickness/font size.
        outline_width: Thickness of the contour lines.
        show_labels: Whether to draw text labels.
    """
    segment_colors = [
        (0, 255, 255),      # Aqua
        (127, 255, 212),    # Aquamarine
        (255, 0, 255),      # Fuchsia
        (255, 215, 0),      # Gold
        (0, 255, 0),        # Lime
        (255, 165, 0),      # Orange
        (255, 0, 0),        # Red
        (64, 224, 208),     # Turquoise
        (238, 130, 238),    # Violet
        (255, 255, 0),      # Yellow
        (0, 0, 255),        # Blue
        (127, 255, 0),      # Chartreuse
        (255, 127, 80),     # Coral
    ]

    if prompt_filter is not None:
        if isinstance(prompt_filter, str):
            prompt_filter = [prompt_filter]
    
    # 1. Input Validation and Path Handling
    if not isinstance(output_path, pathlib.Path) and output_path is not None:
        output_path = pathlib.Path(output_path)
        
    if output_path is not None and output_path.suffix.lower() != ".png":
        raise ValueError(f"Output path must end with .png, got {output_path.suffix}")

    # 2. Image Loading and Resizing
    if isinstance(image, bytes):
        vis_image = Image.open(io.BytesIO(image)).convert("RGBA")
    else:
        vis_image = image.convert("RGBA")

    orig_w, orig_h = vis_image.size
    scale_factor = 1.0
    
    # Calculate new size maintaining aspect ratio
    if max_dimension and max(orig_w, orig_h) > max_dimension:
        scale_factor = max_dimension / max(orig_w, orig_h)
        new_w = int(orig_w * scale_factor)
        new_h = int(orig_h * scale_factor)
        vis_image = vis_image.resize((new_w, new_h), resample=Image.LANCZOS)
    else:
        new_w, new_h = orig_w, orig_h

    # 3. Preparation: Sort and Filter Instances
    # We collect valid instances first to sort them by area.
    # Drawing Largest -> Smallest (Painter's Algo) prevents small masks from being buried.
    valid_instances = []
    
    for idx, instance in enumerate(segmentation.instances):
        if indices is not None and idx not in indices:
            continue
        if prompt_filter is not None and instance.prompt not in prompt_filter:
            continue
        if not np.any(instance.mask):
            continue
            
        # Calculate area for sorting
        area = np.sum(instance.mask)
        valid_instances.append({
            "idx": idx,
            "instance": instance,
            "area": area,
            # Cycle through the predefined segment colors based on index
            "color": segment_colors[idx % len(segment_colors)]
        })

    # Sort: Largest area first (drawn at bottom), Smallest last (drawn on top)
    valid_instances.sort(key=lambda x: x["area"], reverse=True)

    # 4. Create Mask Overlay (Numpy Approach for Clean Overlaps)
    # Instead of blending layers repeatedly (muddy colors), we create one color map.
    # Where masks overlap, the last one drawn (smallest) wins.
    
    # Create an empty RGBA buffer
    overlay_array = np.zeros((new_h, new_w, 4), dtype=np.uint8)
    
    # Queue for outlines and text to draw later (so they are always on top of fills)
    draw_queue = []

    for item in valid_instances:
        instance = item["instance"]
        color = item["color"]
        
        # Resize mask to match the standardized image size
        # Use Nearest Neighbor for masks to keep them binary (0 or 1)
        mask_uint8 = instance.mask.astype(np.uint8)
        if scale_factor != 1.0:
            mask_resized = cv2.resize(mask_uint8, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        else:
            mask_resized = mask_uint8

        # --- FILL LOGIC ---
        # Update the overlay array. 
        # mask_resized > 0 creates a boolean mask for indexing.
        # We replace pixels entirely, ensuring clean colors even on overlaps.
        # Format: R, G, B, A
        fill_color = np.array([color[0], color[1], color[2], int(255 * alpha)], dtype=np.uint8)
        
        # Apply color where mask is present
        # Note: This overwrites whatever was there before (handling overlaps cleanly)
        mask_bool = mask_resized > 0
        overlay_array[mask_bool] = fill_color

        # --- OUTLINE & LABEL PREP ---
        # Calculate contours
        contours, _ = cv2.findContours(mask_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        polygons = []
        for contour in contours:
            pts = [tuple(pt[0]) for pt in contour]
            if len(pts) > 2:
                polygons.append(pts)
        
        if not polygons:
            continue

        # IMPROVED LABEL POSITIONING: Pole of Inaccessibility
        # Calculates the distance to the nearest zero pixel for every pixel
        dist_transform = cv2.distanceTransform(mask_resized, cv2.DIST_L2, 5)
        
        # Find the location of the maximum value (the deepest point inside the mask)
        _, max_val, _, max_loc = cv2.minMaxLoc(dist_transform)
        
        # max_loc is a tuple (x, y)
        label_pos = max_loc
        label_text = f"{instance.prompt} {instance.score:.2f}"
        
        draw_queue.append({
            "polygons": polygons,
            "color": color,
            "text": label_text,
            "pos": label_pos
        })

    # 5. Composite Fills
    # Convert numpy overlay back to PIL
    overlay_image = Image.fromarray(overlay_array, mode="RGBA")
    # Alpha composite the whole overlay layer onto the base image once
    vis_image = Image.alpha_composite(vis_image, overlay_image)

    # 6. Draw Outlines and Text
    draw = ImageDraw.Draw(vis_image)

    # Try to load a font, fall back to default if needed
    try:
        # Scale font size based on image height (approx 2% of height) if not manually specified
        target_font_size = font_size if font_size is not None else max(12, int(new_h * 0.02))
        
        # Try to load a standard font
        # On Linux, DejaVuSans is common. On others, Arial.
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", target_font_size)
        except OSError:
            try:
                font = ImageFont.truetype("arial.ttf", target_font_size)
            except OSError:
                    # Fallback for systems without these fonts or Pillow < 10
                    try:
                        # Pillow 10+ supports size in load_default
                        font = ImageFont.load_default(size=target_font_size)
                    except TypeError:
                        font = ImageFont.load_default()
    except IOError:
        font = ImageFont.load_default()

    for item in draw_queue:
        polygons = item["polygons"]
        color = item["color"]
        text = item["text"]
        lx, ly = item["pos"]

        # Draw Outlines
        stroke_color = color + (255,) # Solid opacity for lines
        for poly in polygons:
            # Close the loop
            if poly[0] != poly[-1]:
                poly.append(poly[0])
            draw.line(poly, fill=stroke_color, width=outline_width)

        if show_labels:
            # Calculate Text Size for Centering
            # (lx, ly) is now the center of the "thickest" part of the mask
            try:
                # Pillow 10+
                left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
                text_w = right - left
                text_h = bottom - top
            except AttributeError:
                # Older Pillow versions
                text_w, text_h = draw.textsize(text, font=font)

            # Center the text on the calculated position
            text_x = lx - (text_w / 2)
            text_y = ly - (text_h / 2)

            # Ensure text doesn't fall off the image edges
            text_x = max(2, min(text_x, new_w - text_w - 2))
            text_y = max(2, min(text_y, new_h - text_h - 2))
            
            # Draw Text Stroke (Shadow/Halo) for readability
            shadow_color = (0, 0, 0, 255)
            text_color = (255, 255, 255, 255)
            
            stroke_width = 2 # Thicker stroke for better contrast inside masks
            
            # Draw halo
            for dx in range(-stroke_width, stroke_width + 1):
                for dy in range(-stroke_width, stroke_width + 1):
                    if dx == 0 and dy == 0: continue
                    # optimization: circular stroke looks better/cleaner
                    if dx*dx + dy*dy > stroke_width*stroke_width: continue 
                    draw.text((text_x + dx, text_y + dy), text, font=font, fill=shadow_color)
            
            # Draw main text
            draw.text((text_x, text_y), text, font=font, fill=text_color)

    # 7. Save
    if output_path is not None:
        vis_image.save(output_path)

    return vis_image