"""DPNet checkout synthesis, adapted for local RPC photos and archived masks."""
import io
import os
import random
import time
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage
from tqdm import tqdm

NUM_CATEGORIES = 200


def buy_strategic(counter, categories=None):
    if categories is None:
        categories = list(range(1, NUM_CATEGORIES + 1))
    selected_categories = np.random.choice(categories, size=random.randint(3, min(10, len(categories))), replace=False)
    num_categories = len(selected_categories)

    if 3 <= num_categories < 5:  # Easy mode: 3∼5
        num_instances = random.randint(num_categories, 10)
        counter['easy_mode'] += 1
    elif 5 <= num_categories < 8:  # Medium mode: 5∼8
        num_instances = random.randint(10, 15)
        counter['medium_mode'] += 1
    else:  # Hard mode: 8∼10
        num_instances = random.randint(15, 20)
        counter['hard_mode'] += 1

    num_per_category = {}
    generated = 0
    for i, category in enumerate(selected_categories):
        i += 1
        if i == num_categories:
            count = num_instances - generated
        else:
            count = random.randint(1, num_instances - (num_categories - i) - generated)
        generated += count
        num_per_category[int(category)] = count

    return num_per_category


def check_iou(annotations, box, threshold=0.5):
    """
    Args:
        annotations:
        box: (x, y, w, h)
        threshold:
    Returns: bool
    """

    cx1, cy1, cw, ch = box
    cx2, cy2 = cx1 + cw, cy1 + ch
    carea = cw * ch
    for ann in annotations:
        x1, y1, w, h = ann['bbox']
        x2, y2 = x1 + w, y1 + h
        area = w * h
        inter_x1 = max(x1, cx1)
        inter_y1 = max(y1, cy1)
        inter_x2 = min(x2, cx2)
        inter_y2 = min(y2, cy2)

        inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
        iou = inter_area / (carea + area - inter_area + 1e-8)  # avoid division by zero
        if iou > threshold:
            return False
    return True


def sample_select_object_index(category, paths, ratio_annotations, threshold=0.45):
    high_threshold_paths = [path for path in paths if ratio_annotations[os.path.basename(path)] > threshold]
    index = random.randint(0, len(high_threshold_paths) - 1)
    path = high_threshold_paths[index]
    return path


def generated_position(width, height, w, h, pad=0):
    x = random.randint(pad, width - w - pad)
    y = random.randint(pad, height - h - pad)
    return x, y


def get_object_bbox(annotation):
    bbox = annotation['bbox']
    x, y, w, h = [int(x) for x in bbox]

    box_pad = max(160, int(max(w, h) * 0.3))
    crop_x1 = max(0, x - box_pad)
    crop_y1 = max(0, y - box_pad)
    x = x - crop_x1
    y = y - crop_y1
    return x, y, w, h


def synthesize(strategics, *, annotations, object_category_paths, ratio_annotations,
               archive, mask_members, background, output_dir, progress=True):
    bg_width, bg_height = background.size
    json_ann = []
    for image_id, num_per_category in tqdm(strategics, disable=not progress):
        bg_img = background.copy()
        synthesize_annotations = []
        for category, count in num_per_category.items():
            category = int(category)
            for _ in range(count):
                paths = object_category_paths[category]

                object_path = sample_select_object_index(category, paths, ratio_annotations, threshold=0.45)

                name = os.path.basename(object_path)
                # The author's masks match padded crops. Source photos here
                # are full-size RPC pictures, so use their original box coordinates.
                ax, ay, aw, ah = map(int, annotations[name]['bbox'])
                with Image.open(object_path) as source:
                    obj = ImageOps.exif_transpose(source).convert("RGB").crop((ax, ay, ax + aw, ay + ah))
                x, y, w, h = get_object_bbox(annotations[name])
                with Image.open(io.BytesIO(archive.read(mask_members[name]))) as source_mask:
                    mask = source_mask.convert('L').crop((x, y, x + w, y + h))

                # Random scale
                # ---------------------------
                scale = random.uniform(0.4, 0.7)
                w, h = int(w * scale), int(h * scale)
                obj = obj.resize((w, h), resample=Image.BILINEAR)
                mask = mask.resize((w, h), resample=Image.BILINEAR)

                # ---------------------------
                # Random rotate
                # ---------------------------
                angle = random.random() * 360
                obj = obj.rotate(angle, resample=Image.BILINEAR, expand=1)
                mask = mask.rotate(angle, resample=Image.BILINEAR, expand=1)

                # ---------------------------
                # Crop according to mask
                # ---------------------------
                where = np.where(np.array(mask))
                y1, x1 = np.amin(where, axis=1)
                y2, x2 = np.amax(where, axis=1)
                obj = obj.crop((x1, y1, x2 + 1, y2 + 1))
                mask = mask.crop((x1, y1, x2 + 1, y2 + 1))
                w, h = obj.width, obj.height

                pad = 2
                pos_x, pos_y = generated_position(bg_width, bg_height, w, h, pad)
                start = time.time()
                threshold = 0.5
                while not check_iou(synthesize_annotations, box=(pos_x, pos_y, w, h), threshold=threshold):
                    if (time.time() - start) > 3:  # cannot find a valid position in 3 seconds
                        start = time.time()
                        threshold += 0.1
                        continue
                    pos_x, pos_y = generated_position(bg_width, bg_height, w, h, pad)

                bg_img.paste(obj, box=(pos_x, pos_y), mask=mask)

                # ---------------------------
                # Find center of mass
                # ---------------------------
                mask_array = np.array(mask)
                center_of_mass = ndimage.center_of_mass(mask_array)  # y, x
                center_of_mass = [int(round(x)) for x in center_of_mass]
                center_of_mass = center_of_mass[1] + pos_x, center_of_mass[0] + pos_y  # map to whole image

                synthesize_annotations.append({
                    'bbox': (pos_x, pos_y, w, h),
                    'category_id': category,
                    'center_of_mass': center_of_mass,
                })

        image_name = '{}.jpg'.format(image_id)
        bg_img.save(os.path.join(output_dir, image_name))
        json_ann.append({'image_id': image_name, 'objects': synthesize_annotations})
    return json_ann
