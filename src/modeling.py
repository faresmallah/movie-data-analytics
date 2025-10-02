from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_squared_error

def get_models():
    return {
        "Linear Regression": LinearRegression(),
        "SVM (linear kernel)": SVR(kernel='linear'),
        "SVM (poly kernel)": SVR(kernel='poly', degree=3),
        "SVM (rbf kernel)": SVR(kernel='rbf'),
        "Neural Network": MLPRegressor(hidden_layer_sizes=(100,), max_iter=1000)
    }

def train_and_evaluate(models, X, y, test_size=0.3, random_states=[1, 20, 40]):
    results = {}
    for name, model in models.items():
        r2_scores, mse_scores = [], []
        for state in random_states:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=state
            )
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            r2_scores.append(r2_score(y_test, y_pred))
            mse_scores.append(mean_squared_error(y_test, y_pred))
        results[name] = {
            "avg_r2": sum(r2_scores) / len(r2_scores),
            "avg_mse": sum(mse_scores) / len(mse_scores)
        }
    return results
