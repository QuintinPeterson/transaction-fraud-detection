import pandas as pd


def load_data(path):
    """Load the transactions and drop exact duplicate rows.

    About 1,000 rows are exact copies. If they stay in, the same transaction can
    land in both the training and test sets and make the model look better than it is.
    """
    data = pd.read_csv(path)
    return data.drop_duplicates().reset_index(drop=True)
