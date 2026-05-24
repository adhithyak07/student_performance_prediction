from sklearn.linear_model import LinearRegression

from sklearn.metrics import r2_score

import dill

def initiate_model_trainer(
    train_arr,
    test_arr
):

    X_train = train_arr[:, :-1]
    y_train = train_arr[:, -1]

    X_test = test_arr[:, :-1]
    y_test = test_arr[:, -1]

    model = LinearRegression()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    score = r2_score(
        y_test,
        predictions
    )

    with open(
        "artifacts/model.pkl",
        "wb"
    ) as f:

        dill.dump(model, f)

    print("R2 Score:", score)