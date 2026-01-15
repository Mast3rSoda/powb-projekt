import os
from typing import List
# zmień na extract_face_hog jeśli chcesz HOG
from source.modals import extract_fp_lbp, extract_face_lbp

# ================= POMOCNICZE FUNKCJE =================


def load_fps(fp_dir: str, limit: int) -> List[List[str]]:
    fps = {}

    for file in os.listdir(fp_dir):
        if not file.lower().endswith(".bmp"):
            continue
        pid = file.split("__")[0]
        fps.setdefault(pid, []).append(os.path.join(fp_dir, file))

    ids = sorted(fps.keys(), key=int)[:limit]

    result = []
    for pid in ids:
        files = fps[pid]
        result.append(files)
    return result


def load_faces(face_dir: str, limit: int) -> List[List[str]]:
    faces = {}

    for file in os.listdir(face_dir):
        if not file.lower().endswith(".jpg"):
            continue
        pid = file.split("_")[1].split(".")[0]
        faces.setdefault(pid, []).append(os.path.join(face_dir, file))

    ids = sorted(faces.keys(), key=int)[:limit]

    # sortuj numerycznie po numerze próbki w nazwie
    result = []
    for pid in ids:
        files = faces[pid]
        files.sort(key=lambda x: int(
            os.path.basename(x).split("_")[0]))
        result.append(files)
    return result


# ================= FUNKCJA GŁÓWNA =================


def load_database(fp_dir, face_dir, limit=25):
    fps = load_fps(fp_dir, limit)
    faces = load_faces(face_dir, limit)

    users = {}
    count = min(len(fps), len(faces), limit)

    for i in range(count):
        # Fingerprints
        fp_paths = fps[i]
        fp_features = [extract_fp_lbp(p) for p in fp_paths]
        fingerprints = [{"path": p, "features": f}
                        for p, f in zip(fp_paths, fp_features)]

        # Faces
        face_paths = faces[i]
        face_features = [extract_face_lbp(p) for p in face_paths]
        faces_data = [{"path": p, "features": f}
                      for p, f in zip(face_paths, face_features)]

        users[f"user_{i+1}"] = {
            "fingerprints": fingerprints,
            "faces": faces_data
        }

    return users
