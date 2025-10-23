from PIL import Image, ImageDraw, ImageFont
import cv2
import numpy as np
import os


# The `CustomText` class in Python defines a customizable text overlay functionality for images using
# specified font settings.
class CustomText:
    def __init__(self, 
                 font_path=None, 
                 font_scale=1.5, 
                 color=(255,255,255)):
        self.font_path = font_path
        self.font_scale = font_scale
        self.color = color
        self._font = None

    def _get_font(self, font_size):
        """Get font with fallback options"""
        if self._font is not None:
            return self._font
            
        # Try to load custom font if path is provided and exists
        if self.font_path and os.path.exists(self.font_path):
            try:
                self._font = ImageFont.truetype(self.font_path, font_size)
                return self._font
            except:
                pass
        
        # Try to load a system font that supports larger sizes
        try:
            # Try common system fonts that support larger sizes
            font_paths = [
                "/System/Library/Fonts/Arial.ttf",
                "/System/Library/Fonts/Helvetica.ttc", 
                "/System/Library/Fonts/Arial.ttf",
                "/Library/Fonts/Arial.ttf"
            ]
            
            for path in font_paths:
                if os.path.exists(path):
                    try:
                        self._font = ImageFont.truetype(path, font_size)
                        return self._font
                    except:
                        continue
        except:
            pass
        
        # Last resort: try to create a font with size
        try:
            self._font = ImageFont.load_default()
            return self._font
        except:
            return None

    def __call__(self, img, text, org):
        img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)

        # Calculate font size based on scale
        font_size = int(24 * self.font_scale)  # Increased base size
        font = self._get_font(font_size)
        
        # If no font loaded, try to create one with a system font
        if font is None:
            try:
                # Try to load Arial or Helvetica directly
                font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", font_size)
            except:
                try:
                    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", font_size)
                except:
                    # Last resort: use default but with explicit size
                    font = ImageFont.load_default()

        draw.text(org, text, font=font, fill=self.color)
        return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
