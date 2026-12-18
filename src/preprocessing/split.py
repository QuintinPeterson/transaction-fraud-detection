from sklearn.model_selection import train_test_split


def split_data(data):
    """Hold out 20% for the final test, keeping the fraud rate the same in both sets."""
    X = data.drop("Class", axis=1)
    y = data["Class"]

    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
