import cv2
import numpy as np
import os

ARM_IMAGES = ["arm1.jpg", "arm2.jpg"]       
BANDAID_PATH = "bandaid.png"               
OUTPUT_DIR = "output"                      
MIN_WOUND_AREA = 300                      



def detect_wound(mask):
   
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_WOUND_AREA:
            continue

  
        rect = cv2.minAreaRect(cnt)  
        (rx, ry), (w, h), angle = rect

        
        M = cv2.moments(cnt)
        if M.get('m00', 0) != 0:
            cx = int(M['m10'] / M['m00'])
            cy = int(M['m01'] / M['m00'])
        else:
            cx, cy = int(rx), int(ry)

    
        while angle > 90:
            angle -= 180
        while angle <= -90:
            angle += 180

       
        if w < h:
            w, h = h, w
            angle += 90
            
            while angle > 90:
                angle -= 180
            while angle <= -90:
                angle += 180

        return (int(cx), int(cy)), (int(w), int(h)), angle

    return None


def overlay_transparent(bg, fg, x, y):
    
    fg_h, fg_w = fg.shape[:2]
    bg_h, bg_w = bg.shape[:2]

    
    x1, y1 = max(x, 0), max(y, 0)
    x2, y2 = min(x + fg_w, bg_w), min(y + fg_h, bg_h)

    if x1 >= x2 or y1 >= y2:
        return bg 

    fg_x1, fg_y1 = x1 - x, y1 - y
    fg_x2, fg_y2 = fg_x1 + (x2 - x1), fg_y1 + (y2 - y1)

    roi_bg = bg[y1:y2, x1:x2]
    roi_fg = fg[fg_y1:fg_y2, fg_x1:fg_x2]

    
    fg_rgb = roi_fg[:, :, :3]
    alpha = roi_fg[:, :, 3] / 255.0
    alpha = alpha[..., None]  # make it (h, w, 1)

   
    blended = alpha * fg_rgb + (1 - alpha) * roi_bg
    bg[y1:y2, x1:x2] = blended.astype(np.uint8)
    return bg


def main():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

   
    bandaid = cv2.imread(BANDAID_PATH, cv2.IMREAD_UNCHANGED)
    if bandaid is None or bandaid.shape[2] != 4:
        raise ValueError("Error: Could not load bandaid.png with alpha channel (4 channels).")

    for img_path in ARM_IMAGES:
        img = cv2.imread(img_path)
        if img is None:
            print(f"[!] Could not read {img_path}, skipping.")
            continue

        original = img.copy()

       
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        
        lower_red1 = np.array([0, 80, 50])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([170, 80, 50])
        upper_red2 = np.array([180, 255, 255])

        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        mask = cv2.bitwise_or(mask1, mask2)

       
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        wound_info = detect_wound(mask)
        if wound_info is None:
            print(f"[!] No clear wound detected in {img_path}. Saving original only.")
            out_path = os.path.join(OUTPUT_DIR, f"{os.path.splitext(os.path.basename(img_path))[0]}_no_wound.png")
            cv2.imwrite(out_path, original)
            continue

        (cx, cy), (w, h), angle = wound_info
       

        min_padding = 0.18  
        target_width = max(1, int(w * (1 + min_padding)))
        target_height = max(1, int(h * (1 + min_padding)))

        bandaid_resized = cv2.resize(bandaid, (target_width, target_height), interpolation=cv2.INTER_LANCZOS4)

        
        (bh, bw) = bandaid_resized.shape[:2]
        center = (bw // 2, bh // 2)
        rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
        cos = np.abs(rot_mat[0, 0])
        sin = np.abs(rot_mat[0, 1])
        new_bw = int((bh * sin) + (bw * cos))
        new_bh = int((bh * cos) + (bw * sin))
        rot_mat[0, 2] += (new_bw / 2) - center[0]
        rot_mat[1, 2] += (new_bh / 2) - center[1]
        bandaid_rotated = cv2.warpAffine(
            bandaid_resized,
            rot_mat,
            (new_bw, new_bh),
            flags=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )

        
        top_left_x = int(cx - new_bw / 2)
        top_left_y = int(cy - new_bh / 2) - 10
        
        if os.path.basename(img_path).lower().startswith("arm1"):
            top_left_x += 10
        
        result = overlay_transparent(img, bandaid_rotated, top_left_x, top_left_y)

        
        comparison = np.hstack([original, result])
        out_path = os.path.join(OUTPUT_DIR, f"{os.path.splitext(os.path.basename(img_path))[0]}_bandaid.png")
        cv2.imwrite(out_path, comparison)

        
        cv2.imshow("Original (left) vs Band-aid Applied (right)", comparison)
        cv2.waitKey(0)

    cv2.destroyAllWindows()
    


if __name__ == "__main__":
    main()
