import csv, json, re
from collections import Counter, defaultdict
from random import Random
from pathlib import Path
import cv2
import numpy as np

classes = ['SAFE','TIGHT','BLOCKED']
with Path('data/gold/motorcycle_dashcam/all_images.csv').open(encoding='utf-8') as file:
    rows = list(csv.DictReader(file))

def features(path):
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise ValueError(f'Gambar tidak terbaca: {path}')
    im = cv2.resize(im,(96,96),interpolation=cv2.INTER_AREA)
    gray = im.astype(np.float32) / 255
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0) / 4
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1) / 4
    return np.concatenate([cv2.resize(channel, (24, 24), interpolation=cv2.INTER_AREA).ravel()
                           for channel in (gray, np.abs(gx), np.abs(gy))])
splits = {split: [] for split in ("train", "valid", "test")}
groups = defaultdict(list)
for row in rows:
    path = Path(row["video"])
    frame = re.search(r"_mp4-(\d+)", path.name).group(1)
    groups[frame].append((path, classes.index(row["verdict"])))

rng = Random(42)
conflicting = {frame for frame, items in groups.items() if len({label for _, label in items}) > 1}
assignment = {}
for label in range(len(classes)):
    frames = sorted(frame for frame, items in groups.items()
                    if frame not in conflicting and items[0][1] == label)
    if len(frames) < 5:
        raise ValueError(f"Perlu minimal 5 frame konsisten untuk kelas {classes[label]}")
    rng.shuffle(frames)
    for frame in frames[:3]:
        assignment[frame] = "test"
    assignment[frames[3]] = "valid"
    for frame in frames[4:]:
        assignment[frame] = "train"

for frame, split in assignment.items():
    items = sorted(groups[frame])
    splits[split].extend(items if split == "train" else items[:1])
train = splits['train']
x = np.stack([features(p) for p,_ in train]).astype(np.float64)
y = np.array([y for _,y in train])
mean = x.mean(axis=0)
x -= mean
target = np.eye(3)[y]
weights = np.sqrt(len(y) / (3*np.bincount(y)[y]))
weighted = np.column_stack((x,np.ones(len(y)))) * weights[:,None]
coef = weighted.T @ np.linalg.solve(weighted @ weighted.T + np.eye(len(y)),target * weights[:,None])
model = Path('models/motorcycle_dashcam_verdict_linear.npz')
np.savez_compressed(model, classes=classes, mean=mean, coef=coef)
report = {}
for split, items in splits.items():
    counts = np.zeros((3,3),dtype=int)
    for path, expected in items:
        predicted = np.argmax(np.r_[features(path)-mean,1.] @ coef)
        counts[expected,predicted] += 1
    report[split] = {'count': len(items), 'labels': dict(Counter(classes[y] for _,y in items)), 'correct': int(counts.trace()), 'confusion': counts.tolist()}
report['classes'] = classes
report['split_seed'] = 42
report['conflicting_frame_ids_excluded'] = sorted(conflicting)
report['test_filenames'] = [path.name for path, _ in splits['test']]
report['limitations'] = 'Balanced test uses one image per original frame ID. All frames come from one clip, so nearby frames may still resemble each other.'
out = Path('out/dashcam_verdict_classifier.json')
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report))
