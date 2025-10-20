import cv2
import numpy as np
import time  # For FPS counter
import sys  # For exiting

# --- CuPy Import and Check ---
# This script requires an NVIDIA GPU and CuPy.
try:
    import cupy as cp
    from cupyx.scipy import ndimage as cupy_nd

    GPU_ENABLED = cp.cuda.is_available()
    if not GPU_ENABLED:
        print("Error: CuPy is installed, but no compatible NVIDIA GPU was found.")
        print("This script requires a GPU. Exiting.")
        sys.exit()
except ImportError:
    print("Error: CuPy or cupyx.scipy not found. 'pip install cupy-cudaXX'")
    print("This script requires GPU acceleration. Exiting.")
    GPU_ENABLED = False
    sys.exit()


# -------------------------------


# --- CuPy Pre-Processing Functions ---

def create_curves_lut_gpu(control_points):
    """
    Creates a 1D LUT on the GPU from 5 control points.
    Control points are (input, output) pairs from 0-255.
    """
    print("Creating 1D Curve LUT on GPU...")
    # Separate control points into x (input) and y (output)
    x_points_cpu = [p[0] for p in control_points]
    y_points_cpu = [p[1] for p in control_points]

    # Upload to GPU
    x_points_gpu = cp.array(x_points_cpu, dtype=cp.float32)
    y_points_gpu = cp.array(y_points_cpu, dtype=cp.float32)

    # Create the full 0-255 input range on GPU
    x_lut_gpu = cp.arange(256, dtype=cp.float32)

    # Interpolate the y-values for the full range
    y_lut_gpu = cp.interp(x_lut_gpu, x_points_gpu, y_points_gpu)

    # Clip to valid 8-bit range and cast
    lut_1d_gpu = cp.clip(y_lut_gpu, 0, 255).astype(cp.uint8)
    return lut_1d_gpu


def apply_curves_cupy(frame_gpu, lut_1d_gpu):
    """
    Applies a pre-computed 1D LUT to all 3 channels of a CuPy frame.
    """
    # CuPy's fancy indexing is extremely fast for LUT lookups
    return lut_1d_gpu[frame_gpu]


def apply_halation_cupy(frame_gpu, strength, threshold, sigma):
    """
    Applies a red/orange "halation" glow around bright EDGES (GPU / CuPy).
    - strength: How much of the glow to blend in.
    - threshold: Brightness level (0-1) to start glowing.
    - sigma: Smoothness/spread of the glow (blur radius).
    """
    # 1. Convert to float [0, 1]
    frame_float = frame_gpu.astype(cp.float32) / 255.0

    # 2. Get Luminance channel (Y)
    # Using Rec. 709 luma coefficients for BGR input
    gray_float = (0.2126 * frame_float[..., 2] +  # R
                  0.7152 * frame_float[..., 1] +  # G
                  0.0722 * frame_float[..., 0])  # B

    # 3. Threshold to get a binary mask of highlights
    bright_mask = cp.where(gray_float > threshold, 1.0, 0.0)

    # 4. Find the *edges* of the bright areas using Sobel filters
    sx = cupy_nd.sobel(bright_mask, axis=0)
    sy = cupy_nd.sobel(bright_mask, axis=1)
    edge_mask = cp.hypot(sx, sy)

    # Normalize edge mask to [0, 1]
    edge_mask_max = cp.max(edge_mask)
    if edge_mask_max > 0:
        edge_mask = edge_mask / edge_mask_max

    # 5. Blur the *edges* to create the "glow"
    glow_map = cupy_nd.gaussian_filter(edge_mask, sigma=sigma)

    # 6. Add the glow back to the original image
    # Split channels
    b, g, r = frame_float[..., 0], frame_float[..., 1], frame_float[..., 2]

    # Add Red glow
    r_new = r + glow_map * strength

    # Add partial Green glow (for orange tint)
    g_new = g + glow_map * (strength * 0.2)

    # 7. Stack channels back together
    blended = cp.stack([b, g_new, r_new], axis=-1)

    # 8. Clip back to [0, 1] range and convert to uint8
    result_gpu = cp.clip(blended * 255.0, 0, 255).astype(cp.uint8)
    return result_gpu


def apply_grain_cupy(frame_gpu, strength, size):
    """
    Applies a film grain effect (GPU / CuPy).
    - strength: Opacity of the grain (0-1).
    - size: Spatial scale of the grain (1.0 = pixel-level, >1.0 = larger chunks).
    """
    if strength == 0 or size <= 0:
        return frame_gpu

    h, w, _ = frame_gpu.shape
    frame_float = frame_gpu.astype(cp.float32) / 255.0

    # 1. Calculate noise dimensions
    noise_h, noise_w = int(h / size), int(w / size)
    if noise_h < 1: noise_h = 1
    if noise_w < 1: noise_w = 1

    # 2. Generate smaller noise map (Gaussian, centered at 0.0)
    noise = cp.random.normal(loc=0.0, scale=0.5, size=(noise_h, noise_w, 3), dtype=cp.float32)

    # 3. Calculate precise zoom factors to match frame dimensions
    zoom_h = h / noise_h
    zoom_w = w / noise_w
    zoom_factors = (zoom_h, zoom_w, 1)

    # 4. Upscale noise to full frame size (bilinear interpolation)
    scaled_noise = cupy_nd.zoom(noise, zoom_factors, order=1)

    # 5. Crop noise to exact frame dimensions (as a safeguard)
    scaled_noise = scaled_noise[0:h, 0:w, :]

    # 6. Add grain to image
    grained_frame = frame_float + scaled_noise * strength

    # Clip and convert back to uint8
    result_gpu = cp.clip(grained_frame * 255.0, 0, 255).astype(cp.uint8)
    return result_gpu


# --- End New Functions ---


def parse_cube_file(filepath):
    """
    Parse a .cube LUT file and return a 3D LUT array (NumPy array)
    """
    with open(filepath, 'r') as f:
        lines = f.readlines()

    lut_size = 33  # Default size
    lut_data = []

    for line in lines:
        line = line.strip()

        # Skip comments and empty lines
        if line.startswith('#') or not line:
            continue

        # Get LUT size
        if line.startswith('LUT_3D_SIZE'):
            lut_size = int(line.split()[-1])
            continue

        # Skip other metadata
        if any(line.startswith(x) for x in ['TITLE', 'DOMAIN_MIN', 'DOMAIN_MAX', 'LUT_1D_SIZE']):
            continue

        # Parse RGB values
        try:
            values = line.split()
            if len(values) == 3:
                r, g, b = map(float, values)
                lut_data.append([b, g, r])  # OpenCV uses BGR
        except ValueError:
            continue

    # Reshape to 3D LUT
    lut_array = np.array(lut_data, dtype=np.float32)

    if lut_array.shape[0] != lut_size * lut_size * lut_size:
        print(
            f"Error: LUT data size ({lut_array.shape[0]}) does not match expected size ({lut_size}^3 = {lut_size ** 3})")
        raise ValueError("LUT file format error or incomplete data.")

    lut_array = lut_array.reshape((lut_size, lut_size, lut_size, 3))

    return lut_array


# --- CPU `apply_3d_lut` function REMOVED ---


def apply_3d_lut_cupy(frame_gpu, lut_3d_gpu):
    """
    Apply a 3D LUT to an image using trilinear interpolation (GPU / CuPy)

    --- NOTE: Input frame_gpu is expected to be uint8 [0-255] ---
    """
    lut_size = lut_3d_gpu.shape[0]

    # Normalize frame to [0, lut_size-1]
    frame_normalized = frame_gpu.astype(cp.float32) / 255.0 * (lut_size - 1)

    # Get integer and fractional parts
    frame_int = frame_normalized.astype(cp.int32)
    frame_frac = frame_normalized - frame_int

    # Clip to valid range
    frame_int = cp.clip(frame_int, 0, lut_size - 2)

    # Get the 8 corner points of the cube
    b0, g0, r0 = frame_int[:, :, 0], frame_int[:, :, 1], frame_int[:, :, 2]
    b1, g1, r1 = b0 + 1, g0 + 1, r0 + 1

    # Get fractional parts
    db, dg, dr = frame_frac[:, :, 0], frame_frac[:, :, 1], frame_frac[:, :, 2]

    # Trilinear interpolation
    c000 = lut_3d_gpu[b0, g0, r0]
    c001 = lut_3d_gpu[b0, g0, r1]
    c010 = lut_3d_gpu[b0, g1, r0]
    c011 = lut_3d_gpu[b0, g1, r1]
    c100 = lut_3d_gpu[b1, g0, r0]
    c101 = lut_3d_gpu[b1, g0, r1]
    c110 = lut_3d_gpu[b1, g1, r0]
    c111 = lut_3d_gpu[b1, g1, r1]

    # Expand dimensions for broadcasting
    db = db[:, :, cp.newaxis]
    dg = dg[:, :, cp.newaxis]
    dr = dr[:, :, cp.newaxis]

    # Interpolate
    c00 = c000 * (1 - dr) + c001 * dr
    c01 = c010 * (1 - dr) + c011 * dr
    c10 = c100 * (1 - dr) + c101 * dr
    c11 = c110 * (1 - dr) + c111 * dr

    c0 = c00 * (1 - dg) + c01 * dg
    c1 = c10 * (1 - dg) + c11 * dg

    result = c0 * (1 - db) + c1 * db

    # Convert back to uint8
    result_gpu = cp.clip(result * 255, 0, 255).astype(cp.uint8)

    return result_gpu


def main():
    # --- Check for GPU one more time before starting ---
    if not GPU_ENABLED:
        print("GPU not available. This script cannot run.")
        return

    # Specify your LUT file path here
    LUT_FILE = "rec709_2383.cube"  # Change this to your LUT file path

    # --- Pre-processing Filter Parameters ---
    g_curve_points_cpu = [(0, 0),
                          (64, 50),
                          (128, 128),
                          (192, 205),
                          (255, 255)]

    g_halation_strength = 0.5  # Blend strength (0.0 - 1.0)
    g_halation_threshold = 0.9  # Brightness to trigger glow (0.0 - 1.0)
    g_halation_sigma = 8.0  # Smoothness/spread of the glow (blur radius)

    g_grain_strength = 0.08  # Opacity of the grain (0.0 - 1.0)
    g_grain_size = 1.5  # Spatial scale (1.0 = pixel, >1.0 = larger)

    # --- Toggles ---
    g_curves_enabled = True
    g_halation_enabled = True
    g_grain_enabled = True
    # ----------------------------------------

    lut_3d_gpu = None
    g_curves_lut_gpu = None

    # Try to load the 3D LUT
    try:
        print(f"Loading LUT from {LUT_FILE}...")
        lut_3d_cpu = parse_cube_file(LUT_FILE)
        print(f"LUT loaded successfully! Size: {lut_3d_cpu.shape}")
        lut_loaded = True

        # --- Upload LUTs to GPU ---
        print("Uploading 3D LUT to GPU...")
        lut_3d_gpu = cp.asarray(lut_3d_cpu)
        print("3D LUT on GPU.")

        # Free up system RAM
        lut_3d_cpu = None

        # Create and upload 1D Curve LUT
        g_curves_lut_gpu = create_curves_lut_gpu(g_curve_points_cpu)
        # -------------------------

    except Exception as e:
        print(f"Error loading LUT: {e}")
        print("Running without 3D LUT. Press 'q' to quit.")
        lut_loaded = False

    # Open camera
    cap = cv2.VideoCapture(0)

    # --- Set FullHD Resolution ---
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    # -----------------------------

    if not cap.isOpened():
        print("Error: Could not open camera")
        return

    # Check actual resolution
    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Attempting 1920x1080. Actual resolution: {actual_width}x{actual_height}")

    print("\nControls:")
    print("  '1'     : Toggle Curves")
    print("  '2'     : Toggle Halation")
    print("  '3'     : Toggle Grain")
    print("  '4'     : Toggle 3D LUT on/off")
    print("  'q'     : Quit")

    lut_enabled = True

    # FPS counter variables
    prev_frame_time = 0
    new_frame_time = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame")
            break

        # Start FPS timer
        new_frame_time = time.time()

        status_lines = []  # To build the status message

        # --- GPU-ONLY PROCESSING ---

        # 1. Upload frame to GPU
        frame_gpu = cp.asarray(frame)

        # 2. --- PRE-PROCESSING ---
        pre_process_status = []
        if g_curves_enabled:
            frame_gpu = apply_curves_cupy(frame_gpu, g_curves_lut_gpu)
            pre_process_status.append("Curves(1)")

        if g_halation_enabled:
            frame_gpu = apply_halation_cupy(frame_gpu,
                                            g_halation_strength,
                                            g_halation_threshold,
                                            g_halation_sigma)
            pre_process_status.append("Halation(2)")

        if g_grain_enabled:
            frame_gpu = apply_grain_cupy(frame_gpu,
                                         g_grain_strength,
                                         g_grain_size)
            pre_process_status.append("Grain(3)")
        # --- END PRE-PROCESSING ---

        # 3. Apply 3D LUT (if loaded and enabled)
        if lut_loaded and lut_enabled:
            frame_gpu = apply_3d_lut_cupy(frame_gpu, lut_3d_gpu)
            status_lines.append(f"LUT(4): ON (GPU)")
        else:
            status_lines.append(f"LUT(4): OFF (GPU)")

        # 4. Add pre-processing status
        if pre_process_status:
            status_lines.append("FX: " + ", ".join(pre_process_status))

        # 5. Download frame from GPU
        processed_frame = cp.asnumpy(frame_gpu)

        color = (0, 255, 0)  # Green for GPU (always)
        # --- END GPU-ONLY PROCESSING ---

        # Calculate and display FPS
        fps = 1 / (new_frame_time - prev_frame_time)
        prev_frame_time = new_frame_time
        cv2.putText(processed_frame, f"FPS: {int(fps)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        # Display status lines
        for i, line in enumerate(status_lines):
            cv2.putText(processed_frame, line, (10, 60 + i * 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # Show frame
        cv2.imshow('Camera Feed - LUT & Effects', processed_frame)

        # Handle key presses
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        # --- 'SPACE' keybinding removed ---

        elif key == ord('1'):
            g_curves_enabled = not g_curves_enabled
            print(f"Curves {'enabled' if g_curves_enabled else 'disabled'}")

        elif key == ord('2'):
            g_halation_enabled = not g_halation_enabled
            print(f"Halation {'enabled' if g_halation_enabled else 'disabled'}")

        elif key == ord('3'):
            g_grain_enabled = not g_grain_enabled
            print(f"Grain {'enabled' if g_grain_enabled else 'disabled'}")

        elif key == ord('4'):  # Toggle 3D LUT
            lut_enabled = not lut_enabled
            print(f"3D LUT {'enabled' if lut_enabled else 'disabled'}")

    # Clean up
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()