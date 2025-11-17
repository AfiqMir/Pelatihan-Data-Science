# src/main.py

from preprocess import load_data, encode_features, split_data
from model import build_model, predict_and_save

def main():
    print("Loading data...")
    train, test = load_data()
    print("Train shape:", train.shape)
    print("Test shape:", test.shape)

    print("\nEncoding categorical features...")
    train, test = encode_features(train, test)

    print("Splitting data...")
    X_train, X_val, y_train, y_val = split_data(train)

    print("Training model...")
    model = build_model()
    model.fit(X_train, y_train)

    print("Predicting & saving submission file...")
    predict_and_save(model, test)

    print("\nDone!")

if __name__ == "__main__":
    main()
