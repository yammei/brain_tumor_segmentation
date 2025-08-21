import os, json, torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

# convert xy & wh (top left & width, height) to x1y1 & x2y2 (top left & bot right)
def _xywh_to_xyxy(box):
    x, y, w, h = box
    return [x, y, x + max(0.0, w), y + max(0.0, h)]

# loads label annotations
class COCODetectionDataset(torch.utils.data.Dataset):
    """
    Minimal COCO detector dataset: returns (image_tensor, target_dict, path)
    - target["boxes"]: FloatTensor [N,4] in xyxy
    - target["labels"]: Int64Tensor [N] in [1..num_classes] (0 is background, not used here)
    - target["image_id"], target["area"], target["iscrowd"]
    """
    def __init__(self, root, split="train", images_subdir=None, ann_file=None, category_names=None):
        """
        root: path to 'archive'
        split: 'train' | 'validate' | 'test'
        images_subdir: override images directory if not root/split
                       e.g., 'images' (so images live in root/split/images)
        ann_file: explicit path to instances_*.json; if None, try:
                  1) root/annotations/instances_{split}.json
                  2) root/{split}/instances_{split}.json
        category_names: optional list/ordering of class names to lock-in
                        mapping; if None we derive from JSON.
        """
        self.root = root
        self.split = split

        # Resolve images directory
        if images_subdir is None:
            # images live directly under root/split
            self.images_dir = os.path.join(root, split)
        else:
            self.images_dir = os.path.join(root, split, images_subdir)

        # Resolve annotation file
        if ann_file is None:
            cand1 = os.path.join(root, "annotations", f"instances_{split}.json")
            cand2 = os.path.join(root, split, f"instances_{split}.json")
            if os.path.isfile(cand1):
                ann_file = cand1
            elif os.path.isfile(cand2):
                ann_file = cand2
            else:
                raise FileNotFoundError(
                    f"Could not find instances_{split}.json in {cand1} or {cand2}. "
                    f"Pass ann_file=... explicitly."
                )
        self.ann_file = ann_file

        with open(self.ann_file, "r") as f:
            coco = json.load(f)

        # Build image index
        self.images = {img["id"]: img for img in coco["images"]}
        # Group annotations by image_id
        anns_by_image = {}
        for ann in coco["annotations"]:
            # Skip annotations with no bbox (shouldn't happen in instances json)
            if "bbox" not in ann: 
                continue
            img_id = ann["image_id"]
            anns_by_image.setdefault(img_id, []).append(ann)
        self.anns_by_image = anns_by_image

        # Category mapping: COCO category_id can be non-contiguous.
        if category_names is not None:
            # Lock mapping to given ordering (1..K)
            self.cat_id_to_idx = {}
            name_to_idx = {n: i+1 for i, n in enumerate(category_names)}
            for cat in coco["categories"]:
                nm = cat["name"]
                if nm in name_to_idx:
                    self.cat_id_to_idx[cat["id"]] = name_to_idx[nm]
            self.idx_to_name = {v: k for k, v in name_to_idx.items()}
        else:
            cat_ids = sorted([c["id"] for c in coco["categories"]])
            self.cat_id_to_idx = {cid: i+1 for i, cid in enumerate(cat_ids)}
            self.idx_to_name = {i+1: next(c["name"] for c in coco["categories"] if c["id"]==cid)
                                for i, cid in enumerate(cat_ids)}

        # Stable list of image_ids available in both images and annotations (some COCOs omit images without anns)
        self.image_ids = sorted([img_id for img_id in self.images.keys() if img_id in self.anns_by_image or split in ("test","validate","val")])

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        img_info = self.images[img_id]

        # Resolve image path (COCO stores file_name)
        file_name = img_info["file_name"]
        img_path = os.path.join(self.images_dir, file_name)
        if not os.path.isfile(img_path):
            # Sometimes images are nested; try basename fallback
            img_path = os.path.join(self.images_dir, os.path.basename(file_name))
            if not os.path.isfile(img_path):
                raise FileNotFoundError(f"Image file not found: {file_name} under {self.images_dir}")

        img = Image.open(img_path).convert("RGB")

        anns = self.anns_by_image.get(img_id, [])
        boxes, labels, areas, iscrowd = [], [], [], []
        W = img_info.get("width", img.size[0])
        H = img_info.get("height", img.size[1])

        for a in anns:
            if a.get("iscrowd", 0) == 1:
                # You can skip crowd for training if desired; here we keep but mark iscrowd=1
                pass
            bx = _xywh_to_xyxy(a["bbox"])
            # Filter invalid (zero or negative area after clamp)
            x1, y1, x2, y2 = bx
            if x2 <= x1 or y2 <= y1:
                continue
            # Clamp to image
            x1 = max(0.0, min(x1, W - 1))
            y1 = max(0.0, min(y1, H - 1))
            x2 = max(0.0, min(x2, W - 1))
            y2 = max(0.0, min(y2, H - 1))
            if x2 <= x1 or y2 <= y1:
                continue

            boxes.append([x1, y1, x2, y2])
            labels.append(self.cat_id_to_idx.get(a["category_id"], 0))  # unknown mapped to background (rare)
            areas.append(a.get("area", (x2 - x1) * (y2 - y1)))
            iscrowd.append(a.get("iscrowd", 0))

        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([img_id], dtype=torch.int64),
            "area": torch.tensor(areas, dtype=torch.float32) if areas else torch.zeros((0,), dtype=torch.float32),
            "iscrowd": torch.tensor(iscrowd, dtype=torch.int64) if iscrowd else torch.zeros((0,), dtype=torch.int64),
        }
        return to_tensor(img), target, img_path

def coco_collate_fn(batch):
    imgs, targets, paths = list(zip(*batch))
    return list(imgs), list(targets), list(paths)
