import numpy as np

segment_colors = [
    # --- Original List ---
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
    
    # --- Pinks & Purples ---
    (220, 20, 60),      # Crimson
    (255, 20, 147),     # Deep Pink
    (255, 105, 180),    # Hot Pink
    (186, 85, 211),     # Medium Orchid
    (148, 0, 211),      # Dark Violet
    (128, 0, 128),      # Purple
    (75, 0, 130),       # Indigo
    (102, 51, 153),     # Rebecca Purple
    (221, 160, 221),    # Plum

    # --- Blues & Cyans ---
    (106, 90, 205),     # Slate Blue
    (65, 105, 225),     # Royal Blue
    (30, 144, 255),     # Dodger Blue
    (0, 191, 255),      # Deep Sky Blue
    (100, 149, 237),    # Cornflower Blue
    (70, 130, 180),     # Steel Blue
    (0, 128, 128),      # Teal
    (0, 139, 139),      # Dark Cyan
    (0, 0, 128),        # Navy
    (25, 25, 112),      # Midnight Blue

    # --- Greens ---
    (0, 255, 127),      # Spring Green
    (46, 139, 87),      # Sea Green
    (34, 139, 34),      # Forest Green
    (0, 100, 0),        # Dark Green
    (107, 142, 35),     # Olive Drab
    (128, 128, 0),      # Olive
    (154, 205, 50),     # Yellow Green

    # --- Reds, Oranges & Browns ---
    (250, 128, 114),    # Salmon
    (255, 99, 71),      # Tomato
    (255, 69, 0),       # Orange Red
    (210, 105, 30),     # Chocolate
    (160, 82, 45),      # Sienna
    (139, 69, 19),      # Saddle Brown
    (128, 0, 0),        # Maroon
    (165, 42, 42),      # Brown
    
    # --- Yellows & Beiges ---
    (218, 165, 32),     # Goldenrod
    (189, 183, 107),    # Dark Khaki
    (240, 230, 140),    # Khaki
    (244, 164, 96),     # Sandy Brown
    (255, 228, 196),    # Bisque

    # --- Greys/Neutrals (useful for background/noise classes) ---
    (112, 128, 144),    # Slate Gray
    (192, 192, 192),    # Silver
    (47, 79, 79),       # Dark Slate Gray
]
segment_colors_np = np.array(segment_colors)