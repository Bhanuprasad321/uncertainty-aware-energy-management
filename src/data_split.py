def split_dataset(df):
    if len(df) < 5:
        raise ValueError("Not enough observations to split.")

    if not df.index.is_monotonic_increasing or not df.index.is_unique:
        raise ValueError("Expected unique chronological timestamps.")

    n = len(df)

    train_end = int(n * 0.60)
    val_end = int(n * 0.80)

    train = df.iloc[:train_end].copy()
    validation = df.iloc[train_end:val_end].copy()
    test = df.iloc[val_end:].copy()

    return train, validation, test