# src/preprocess.py

import pandas as pd
from sklearn.preprocessing import LabelEncoder
from config import TARGET, TRAIN_PATH, TEST_PATH, TEST_SIZE, RANDOM_STATE

def load_data():
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    return train, test


def encode_features(train, test):
    train = train.copy()
    test = test.copy()

    categorical_cols = [
        "nama_mobil",
        "lokasi",
        "jenis_bahan_bakar",
        "transmisi",
        "tipe_pemilik",
    ]

    encoder = LabelEncoder()

    for col in categorical_cols:
        combined = pd.concat([train[col], test[col]], axis=0)
        encoder.fit(combined)

        train[col] = encoder.transform(train[col])
        test[col] = encoder.transform(test[col])

    return train, test


def split_data(train):
    from sklearn.model_selection import train_test_split
    
    X = train.drop(columns=[TARGET])
    y = train[TARGET]

    return train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )
