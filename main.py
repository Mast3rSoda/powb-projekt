from source.db import load_database

if __name__ == "__main__":
    db = load_database(
        "./ds/SOCOFing/Real",
        "./ds/faces",
        limit=5
    )

    u = db["user_1"]
    print("Fingerprints:", len(u["fingerprints"]), u["fingerprints"][0].shape)
    print("Faces:", len(u["faces"]), u["faces"][0].shape)
