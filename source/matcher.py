import numpy as np


# ================= METRYKI =================

def euclidean(a: np.ndarray, b: np.ndarray) -> float:
    return np.linalg.norm(a - b)


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    return 1.0 - (np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# ================= MATCHING JEDNEJ MODALNOŚCI =================

def match_feature(sample: np.ndarray, templates: list, metric="euclidean") -> float:
    """
    sample    – wektor cech próbki testowej
    templates – lista słowników {"path", "features"}
    """
    scores = []

    for t in templates:
        feat = t["features"]

        if metric == "euclidean":
            scores.append(euclidean(sample, feat))
        elif metric == "cosine":
            scores.append(cosine_distance(sample, feat))

    return min(scores)   # najlepsze dopasowanie (nearest neighbor)


# ================= SCORE-LEVEL FUSION =================

def multimodal_match(
    fp_sample: np.ndarray,
    face_sample: np.ndarray,
    user_fp_templates: list,
    user_face_templates: list,
    w_fp: float = 0.5,
    w_face: float = 0.5
):
    fp_score = match_feature(fp_sample, user_fp_templates, metric="euclidean")
    face_score = match_feature(
        face_sample, user_face_templates, metric="euclidean")

    fused_score = w_fp * fp_score + w_face * face_score

    return fused_score, fp_score, face_score


# ================= IDENTYFIKACJA 1:N =================

def identify_single(sample, database, modality="face"):
    scores = {}

    for user_id, data in database.items():
        templates = data["faces"] if modality == "face" else data["fingerprints"]
        scores[user_id] = match_feature(sample, templates)

    best_user = min(scores, key=scores.get)
    return best_user, scores


def identify(fp_sample: np.ndarray, face_sample: np.ndarray, database: dict):
    results = {}

    for user_id, data in database.items():
        fused, fp_s, face_s = multimodal_match(
            fp_sample,
            face_sample,
            data["fingerprints"],
            data["faces"]
        )

        results[user_id] = {
            "fused": fused,
            "fingerprint": fp_s,
            "face": face_s
        }

    best_user = min(results, key=lambda u: results[u]["fused"])
    return best_user, results


def debug_identify(fp_sample: np.ndarray, face_sample: np.ndarray, database: dict):
    print("=== DEBUG IDENTYFIKACJA ===")
    results = {}

    for user_id, data in database.items():
        fp_scores = []
        for i, fp_template in enumerate(data["fingerprints"]):
            s = np.linalg.norm(fp_sample - fp_template["features"])
            fp_scores.append(s)
            print(f"{user_id} FP sample {i}: {s:.4f}")

        face_scores = []
        for i, face_template in enumerate(data["faces"]):
            s = np.linalg.norm(face_sample - face_template["features"])
            face_scores.append(s)
            print(f"{user_id} FACE sample {i}: {s:.4f}")

        fp_score = min(fp_scores)
        face_score = min(face_scores)
        fused_score = 0.5 * fp_score + 0.5 * face_score

        results[user_id] = {
            "fused": fused_score,
            "fingerprint": fp_score,
            "face": face_score
        }

        print(f"{user_id} -> FP: {fp_score:.4f}, FACE: {face_score:.4f}, FUSED: {fused_score:.4f}")
        print("-" * 40)

    best_user = min(results, key=lambda u: results[u]["fused"])
    print(f"=== BEST USER: {best_user} ===")
    return best_user, results

