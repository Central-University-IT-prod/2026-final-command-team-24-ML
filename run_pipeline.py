import logging

from pipeline import build_target, build_features, train_model

if __name__ == "__main__":
    df = build_target()
    df = build_features(df)
    model = train_model(df)
